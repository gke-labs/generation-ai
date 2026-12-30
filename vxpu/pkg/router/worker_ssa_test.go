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

func rewriteDefineFunction(req *pb.DefineFunctionRequest, device string) (*pb.DefineFunctionRequest, int) {
	rewritten, summary := rewriteDefineFunctionForDevice(req, device)
	return rewritten, countRewrites(summary)
}

func rewriteDefineFunctionWithRules(req *pb.DefineFunctionRequest, rules []ssaRewriteRule) (*pb.DefineFunctionRequest, int) {
	rewritten, summary := rewriteDefineFunctionWithRuleSummary(req, rules)
	return rewritten, countRewrites(summary)
}

func testSlotMeta(dtype string, shape ...int64) *pb.SlotMeta {
	return &pb.SlotMeta{Dtype: dtype, Shape: shape}
}

func rmsNormOp(inSlot, wSlot uint32, eps float64) *pb.FunctionOp {
	return &pb.FunctionOp{
		Op:   "aten.rms_norm.default",
		Args: []*pb.OpArg{slotArg(inSlot), seqArg(intArg(4)), slotArg(wSlot), fltArg(eps)},
	}
}

func makeDequantMatmulReq(withSharedUse, outputIntermediate, withBarrier bool) *pb.DefineFunctionRequest {
	ops := []*pb.FunctionOp{
		{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(1)}},                                              // 3
		{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(3), {Kind: &pb.OpArg_DtypeVal{DtypeVal: "bf16"}}}}, // 4
		{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(4), slotArg(2)}},                                 // 5
	}
	meta := []*pb.SlotMeta{
		testSlotMeta("bfloat16", 2, 4), testSlotMeta("float8_e4m3fn", 4, 4), testSlotMeta("bfloat16", 4, 4),
		testSlotMeta("float8_e4m3fn", 4, 4), testSlotMeta("bfloat16", 4, 4), testSlotMeta("bfloat16", 4, 4),
	}
	mmSlot := uint32(6)
	if withBarrier {
		ops = append(ops, &pb.FunctionOp{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(1)}})
		meta = append(meta, testSlotMeta("float8_e4m3fn", 4, 4))
		mmSlot = 7
	}
	ops = append(ops, &pb.FunctionOp{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(5)}})
	meta = append(meta, testSlotMeta("bfloat16", 2, 4))
	outputs := []uint32{mmSlot}
	if withSharedUse {
		ops = append(ops, &pb.FunctionOp{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(5)}})
		meta = append(meta, testSlotMeta("bfloat16", 4, 4))
		outputs = append(outputs, mmSlot+1)
	}
	if outputIntermediate {
		outputs = append(outputs, 5)
	}
	return &pb.DefineFunctionRequest{
		SessionId: "sess-ssa", Name: "dequant_mm", NumInputs: 3, Ops: ops,
		OutputSlots: outputs, Compile: true, CompileMode: "reduce-overhead", SlotMeta: meta,
	}
}

func dequantMatmulTestRule() ssaRewriteRule {
	return ssaRewriteRule{
		opNames: []string{"aten.mm.default"},
		match: func(g *ssaGraph, mm *ssaNode) *ssaRewrite {
			xSlot, okX := firstSlotArg(mm.op)
			if !okX || len(mm.op.GetArgs()) != 2 {
				return nil
			}
			rhs, okR := mm.op.GetArgs()[1].GetKind().(*pb.OpArg_ValueSlot)
			if !okR {
				return nil
			}
			mul := g.producer(rhs.ValueSlot)
			if mul == nil || mul.op.GetOp() != "aten.mul.Tensor" || len(mul.op.GetArgs()) != 2 {
				return nil
			}
			castIn, okC := firstSlotArg(mul.op)
			scale, okS := mul.op.GetArgs()[1].GetKind().(*pb.OpArg_ValueSlot)
			if !okC || !okS {
				return nil
			}
			wTransposed, casts := g.stripTransparent(castIn, mm, peelCasts)
			if len(casts) != 1 {
				return nil
			}
			wBase, views := g.stripTransparent(wTransposed, mm, peelViews)
			if len(views) != 1 || views[0].op.GetOp() != "aten.t.default" {
				return nil
			}
			matched := append(append([]*ssaNode{mm, mul}, casts...), views...)
			rw := g.newRewrite(mm, matched...)
			outs := rw.emit(&pb.FunctionOp{
				Op:   "vxpu.test_fp8_mm.default",
				Args: []*pb.OpArg{slotArg(xSlot), slotArg(wBase), slotArg(scale.ValueSlot)},
			}, g.meta(mm.outputs[0]))
			rw.replaceSlot(mm.outputs[0], outs[0])
			return rw
		},
	}
}

func unaryReplaceRule(fromOp, toOp string) ssaRewriteRule {
	return ssaRewriteRule{
		opNames: []string{fromOp},
		match: func(g *ssaGraph, n *ssaNode) *ssaRewrite {
			in, _ := firstSlotArg(n.op)
			rw := g.newRewrite(n, n)
			outs := rw.emit(&pb.FunctionOp{Op: toOp, Args: []*pb.OpArg{slotArg(in)}}, g.meta(n.outputs[0]))
			rw.replaceSlot(n.outputs[0], outs[0])
			return rw
		},
	}
}

func forwardFirstArgRule(fromOp string) ssaRewriteRule {
	return ssaRewriteRule{
		opNames: []string{fromOp},
		match: func(g *ssaGraph, n *ssaNode) *ssaRewrite {
			src, _ := firstSlotArg(n.op)
			rw := g.newRewrite(n, n)
			rw.replaceSlot(n.outputs[0], src)
			return rw
		},
	}
}

func TestSSAGraph_DeadIntermediatePruningAndSharedPreservation(t *testing.T) {
	rule := []ssaRewriteRule{dequantMatmulTestRule()}

	t.Run("prunes dead intermediate chain", func(t *testing.T) {
		req := makeDequantMatmulReq(false, false, false)
		orig := proto.CloneOf(req)
		got, n := rewriteDefineFunctionWithRules(req, rule)
		if n != 1 || !proto.Equal(req, orig) {
			t.Fatalf("rewrites=%d mutated=%v, want 1 and immutable", n, !proto.Equal(req, orig))
		}
		if len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != "vxpu.test_fp8_mm.default" ||
			!slices.Equal(got.GetOutputSlots(), []uint32{3}) || len(got.GetSlotMeta()) != 4 ||
			!got.GetCompile() || got.GetCompileMode() != "reduce-overhead" {
			t.Fatalf("unexpected rewritten graph: ops=%v outputs=%v meta=%d mode=%q",
				got.GetOps(), got.GetOutputSlots(), len(got.GetSlotMeta()), got.GetCompileMode())
		}
	})

	t.Run("preserves shared intermediate with outside consumer", func(t *testing.T) {
		got, n := rewriteDefineFunctionWithRules(makeDequantMatmulReq(true, false, false), rule)
		want := []string{"aten.t.default", "aten.to.dtype", "aten.mul.Tensor", "vxpu.test_fp8_mm.default", "aten.relu.default"}
		if n != 1 || len(got.GetOps()) != len(want) || !slices.Equal(got.GetOutputSlots(), []uint32{6, 7}) {
			t.Fatalf("n=%d ops=%v outputs=%v", n, got.GetOps(), got.GetOutputSlots())
		}
		for i, w := range want {
			if got.GetOps()[i].GetOp() != w {
				t.Fatalf("ops[%d] = %q, want %q", i, got.GetOps()[i].GetOp(), w)
			}
		}
	})

	t.Run("preserves intermediate referenced by output_slots", func(t *testing.T) {
		got, n := rewriteDefineFunctionWithRules(makeDequantMatmulReq(false, true, false), rule)
		if n != 1 || len(got.GetOps()) != 4 || got.GetOps()[3].GetOp() != "vxpu.test_fp8_mm.default" ||
			!slices.Equal(got.GetOutputSlots(), []uint32{6, 5}) {
			t.Fatalf("n=%d ops=%v outputs=%v", n, got.GetOps(), got.GetOutputSlots())
		}
	})

	t.Run("preserves multi-output op only while sibling output is live", func(t *testing.T) {
		m := testSlotMeta("bfloat16", 2, 4)
		mkReq := func(outputs []uint32) *pb.DefineFunctionRequest {
			return &pb.DefineFunctionRequest{
				NumInputs: 3,
				Ops: []*pb.FunctionOp{
					{Op: fusedAddRMSNormWorkerOp, UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(0), slotArg(1), slotArg(2), fltArg(1e-6)}},
					{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(3)}},
				},
				OutputSlots: outputs,
				SlotMeta:    []*pb.SlotMeta{m, m, testSlotMeta("bfloat16", 4), m, m, m},
			}
		}
		// Replace relu(slot 3) with silu(slot 0), dropping the only consumer of output 3.
		dropSlot3 := []ssaRewriteRule{{
			opNames: []string{"aten.relu.default"},
			match: func(g *ssaGraph, n *ssaNode) *ssaRewrite {
				rw := g.newRewrite(n, n)
				outs := rw.emit(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(0)}}, g.meta(n.outputs[0]))
				rw.replaceSlot(n.outputs[0], outs[0])
				return rw
			},
		}}
		// Sibling output 4 is live in output_slots -> multi-output op must stay alive.
		got, n := rewriteDefineFunctionWithRules(mkReq([]uint32{5, 4}), dropSlot3)
		if n != 1 || len(got.GetOps()) != 2 || got.GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp ||
			got.GetOps()[1].GetOp() != "aten.silu.default" || !slices.Equal(got.GetOutputSlots(), []uint32{5, 4}) {
			t.Fatalf("live sibling: n=%d ops=%v outputs=%v", n, got.GetOps(), got.GetOutputSlots())
		}
		// Neither output 3 nor sibling 4 is live -> multi-output op is pruned.
		gotPruned, n := rewriteDefineFunctionWithRules(mkReq([]uint32{5}), dropSlot3)
		if n != 1 || len(gotPruned.GetOps()) != 1 || gotPruned.GetOps()[0].GetOp() != "aten.silu.default" ||
			!slices.Equal(gotPruned.GetOutputSlots(), []uint32{3}) {
			t.Fatalf("dead sibling: n=%d ops=%v outputs=%v", n, gotPruned.GetOps(), gotPruned.GetOutputSlots())
		}
	})
}

func TestSSAGraph_MutationBarrierAndAliasingSafety(t *testing.T) {
	m := testSlotMeta("bfloat16", 2, 4)

	t.Run("rejects rewrite across mutation barrier", func(t *testing.T) {
		req := makeDequantMatmulReq(false, false, true)
		if got, n := rewriteDefineFunctionWithRules(req, []ssaRewriteRule{dequantMatmulTestRule()}); n != 0 || got != req {
			t.Fatalf("rewrites = %d, want 0 across mutation barrier", n)
		}
	})

	t.Run("impure replacement runs in isolated pass", func(t *testing.T) {
		mkReq := func() *pb.DefineFunctionRequest {
			return &pb.DefineFunctionRequest{
				NumInputs: 3,
				Ops: []*pb.FunctionOp{
					{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
					{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(0)}},
					rmsNormOp(3, 2, 1e-6),
				},
				OutputSlots: []uint32{5, 4},
				SlotMeta:    []*pb.SlotMeta{m, m, testSlotMeta("bfloat16", 4), m, m, m},
			}
		}
		negToImpure := unaryReplaceRule("aten.neg.default", "aten.custom_impure.default")
		idx := slices.IndexFunc(defaultRewriteRules, func(r ssaRewriteRule) bool { return r.name == fusedAddRMSNormRuleName })
		if idx < 0 {
			t.Fatalf("missing built-in rule %q", fusedAddRMSNormRuleName)
		}
		fusedRule := defaultRewriteRules[idx]
		got, n := rewriteDefineFunctionWithRules(mkReq(), []ssaRewriteRule{negToImpure, fusedRule})
		if n != 1 || len(got.GetOps()) != 3 || got.GetOps()[1].GetOp() != "aten.custom_impure.default" ||
			got.GetOps()[2].GetOp() != "aten.rms_norm.default" {
			t.Fatalf("impure-first got n=%d ops=%v", n, got.GetOps())
		}
		g, ok := newSSAGraph(mkReq())
		if !ok {
			t.Fatalf("newSSAGraph failed")
		}
		if pass1 := collectPassRewrites(g, []ssaRewriteRule{fusedRule, negToImpure}); len(pass1) != 1 ||
			pass1[0].ops[0].op.GetOp() != fusedAddRMSNormWorkerOp {
			t.Fatalf("pass1 rewrites = %d, want only pure fusion (impure deferred to next pass)", len(pass1))
		}
	})

	t.Run("pure rewrites batch past maxRewritePasses in a single pass", func(t *testing.T) {
		const numLayers = maxRewritePasses + 4
		idx := slices.IndexFunc(defaultRewriteRules, func(r ssaRewriteRule) bool { return r.name == fusedAddRMSNormRuleName })
		if idx < 0 {
			t.Fatalf("missing built-in rule %q", fusedAddRMSNormRuleName)
		}
		fusedRule := defaultRewriteRules[idx]
		req := &pb.DefineFunctionRequest{
			NumInputs: 3,
			SlotMeta:  []*pb.SlotMeta{m, m, testSlotMeta("bfloat16", 4)},
		}
		cur := uint32(0)
		for range numLayers {
			addSlot := uint32(len(req.SlotMeta))
			req.Ops = append(req.Ops, &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(cur), slotArg(1)}})
			req.SlotMeta = append(req.SlotMeta, m)
			normSlot := uint32(len(req.SlotMeta))
			req.Ops = append(req.Ops, rmsNormOp(addSlot, 2, 1e-6))
			req.SlotMeta = append(req.SlotMeta, m)
			cur = normSlot
		}
		req.OutputSlots = []uint32{cur}

		g, ok := newSSAGraph(req)
		if !ok {
			t.Fatalf("newSSAGraph failed")
		}
		if pass1 := collectPassRewrites(g, []ssaRewriteRule{fusedRule}); len(pass1) != numLayers {
			t.Fatalf("collectPassRewrites batched %d pure rewrites, want %d in one pass", len(pass1), numLayers)
		}
		got, count := rewriteDefineFunctionWithRules(req, []ssaRewriteRule{fusedRule})
		if count != numLayers || len(got.GetOps()) != numLayers {
			t.Fatalf("got count=%d ops=%d, want %d", count, len(got.GetOps()), numLayers)
		}
	})

	t.Run("enforces aliasing safety on view, copy-capable, and transitive views", func(t *testing.T) {
		aliasToClone := []ssaRewriteRule{unaryReplaceRule("aten.alias.default", "aten.clone.default")}
		escaped := &pb.DefineFunctionRequest{
			NumInputs:   1,
			Ops:         []*pb.FunctionOp{{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(0)}}},
			OutputSlots: []uint32{1},
			SlotMeta:    []*pb.SlotMeta{m, m},
		}
		if got, n := rewriteDefineFunctionWithRules(escaped, aliasToClone); n != 0 || got != escaped {
			t.Fatalf("escaped alias_to_clone = %d, want 0", n)
		}
		mutated := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(0)}},
				{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(0)}},
			},
			OutputSlots: []uint32{0},
			SlotMeta:    []*pb.SlotMeta{m, m, m},
		}
		if got, n := rewriteDefineFunctionWithRules(mutated, aliasToClone); n != 0 || got != mutated {
			t.Fatalf("mutated alias_to_clone = %d, want 0", n)
		}
		got, n := rewriteDefineFunctionWithRules(escaped, []ssaRewriteRule{forwardFirstArgRule("aten.alias.default")})
		if n != 1 || len(got.GetOps()) != 0 || !slices.Equal(got.GetOutputSlots(), []uint32{0}) {
			t.Fatalf("elim alias got n=%d ops=%v outputs=%v", n, got.GetOps(), got.GetOutputSlots())
		}
		for _, tc := range []struct {
			name string
			op   *pb.FunctionOp
		}{
			{"clone", &pb.FunctionOp{Op: "aten.clone.default", Args: []*pb.OpArg{slotArg(1)}}},
			{"contiguous", &pb.FunctionOp{Op: "aten.contiguous.default", Args: []*pb.OpArg{slotArg(1)}}},
			{"reshape", &pb.FunctionOp{Op: "aten.reshape.default", Args: []*pb.OpArg{slotArg(1), seqArg(intArg(4), intArg(2))}}},
			{"to_dtype", &pb.FunctionOp{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(1), {Kind: &pb.OpArg_DtypeVal{DtypeVal: "bfloat16"}}}}},
		} {
			req := &pb.DefineFunctionRequest{
				NumInputs: 1,
				Ops: []*pb.FunctionOp{
					{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(0)}},
					tc.op,
					{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(0)}},
					{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(2)}},
				},
				OutputSlots: []uint32{4},
				SlotMeta:    []*pb.SlotMeta{m, testSlotMeta("bfloat16", 4, 2), testSlotMeta("bfloat16", 4, 2), m, testSlotMeta("bfloat16", 4, 2)},
			}
			if got, n := rewriteDefineFunctionWithRules(req, []ssaRewriteRule{forwardFirstArgRule(tc.op.GetOp())}); n != 0 || got != req {
				t.Fatalf("%s forwarding across barrier = %d, want 0", tc.name, n)
			}
		}
		// Transitive view of a fresh clone outliving a mutation barrier must reject forwarding clone(x) -> x.
		transitive := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.clone.default", Args: []*pb.OpArg{slotArg(0)}},           // 1 (fresh copy)
				{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(1)}},               // 2 (view of copy, same epoch)
				{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(0)}}, // 3 (mutates input 0)
				{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(2)}},            // 4 (reads view across barrier)
			},
			OutputSlots: []uint32{4},
			SlotMeta:    []*pb.SlotMeta{m, m, testSlotMeta("bfloat16", 4, 2), m, testSlotMeta("bfloat16", 4, 2)},
		}
		if got, n := rewriteDefineFunctionWithRules(transitive, []ssaRewriteRule{forwardFirstArgRule("aten.clone.default")}); n != 0 || got != transitive {
			t.Fatalf("transitive view clone forwarding = %d, want 0", n)
		}
		// Transitive view mutated in-place must also reject forwarding clone(x) -> x.
		transitiveMutated := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.clone.default", Args: []*pb.OpArg{slotArg(0)}},           // 1
				{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(1)}},           // 2
				{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(2), slotArg(2)}}, // 3 (mutates copy's alias)
			},
			OutputSlots: []uint32{0},
			SlotMeta:    []*pb.SlotMeta{m, m, m, m},
		}
		if got, n := rewriteDefineFunctionWithRules(transitiveMutated, []ssaRewriteRule{forwardFirstArgRule("aten.clone.default")}); n != 0 || got != transitiveMutated {
			t.Fatalf("transitive mutated clone forwarding = %d, want 0", n)
		}
		// Transitive select.int view mutated in-place must reject forwarding clone(x) -> x.
		selectMutated := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.clone.default", Args: []*pb.OpArg{slotArg(0)}},                    // 1
				{Op: "aten.select.int", Args: []*pb.OpArg{slotArg(1), intArg(0), intArg(0)}}, // 2
				{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(2), slotArg(2)}},          // 3
			},
			OutputSlots: []uint32{0},
			SlotMeta:    []*pb.SlotMeta{m, m, testSlotMeta("bfloat16", 4), testSlotMeta("bfloat16", 4)},
		}
		if got, n := rewriteDefineFunctionWithRules(selectMutated, []ssaRewriteRule{forwardFirstArgRule("aten.clone.default")}); n != 0 || got != selectMutated {
			t.Fatalf("select mutated clone forwarding = %d, want 0", n)
		}
		// Mutating the second output of aten.split.Tensor on a clone must also reject forwarding clone(x) -> x.
		splitMutated := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.clone.default", Args: []*pb.OpArg{slotArg(0)}},                                         // 1
				{Op: "aten.split.Tensor", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(1), intArg(2), intArg(-1)}}, // 2, 3
				{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(3), slotArg(3)}},                               // 4 (mutates second chunk)
			},
			OutputSlots: []uint32{0},
			SlotMeta: []*pb.SlotMeta{
				m, m, testSlotMeta("bfloat16", 2, 2), testSlotMeta("bfloat16", 2, 2), testSlotMeta("bfloat16", 2, 2),
			},
		}
		if got, n := rewriteDefineFunctionWithRules(splitMutated, []ssaRewriteRule{forwardFirstArgRule("aten.clone.default")}); n != 0 || got != splitMutated {
			t.Fatalf("split mutated clone forwarding = %d, want 0", n)
		}
		// Replacing a mutated select.int view of an input with a fresh clone must be rejected.
		selectToClone := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.select.int", Args: []*pb.OpArg{slotArg(0), intArg(0), intArg(0)}}, // 1
				{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(1)}},          // 2
			},
			OutputSlots: []uint32{0},
			SlotMeta:    []*pb.SlotMeta{m, testSlotMeta("bfloat16", 4), testSlotMeta("bfloat16", 4)},
		}
		if got, n := rewriteDefineFunctionWithRules(selectToClone, []ssaRewriteRule{unaryReplaceRule("aten.select.int", "aten.clone.default")}); n != 0 || got != selectToClone {
			t.Fatalf("mutated select_to_clone = %d, want 0", n)
		}
		// In-place mutators must remain non-pure barriers.
		for _, opName := range []string{"aten.index_copy_.default", "aten.copy_.default", "aten.scatter_add_.default"} {
			if isPureOp(&pb.FunctionOp{Op: opName}) {
				t.Fatalf("expected mutator %q to remain impure", opName)
			}
		}
	})

	t.Run("rejects forward-slot forwarding to later producer", func(t *testing.T) {
		req := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(0)}},
				{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}},
				{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(1)}},
			},
			OutputSlots: []uint32{3},
			SlotMeta:    []*pb.SlotMeta{m, m, m, m},
		}
		badForward := []ssaRewriteRule{{
			opNames: []string{"aten.neg.default"},
			match: func(g *ssaGraph, n *ssaNode) *ssaRewrite {
				rw := g.newRewrite(n, n)
				rw.replaceSlot(1, 2)
				return rw
			},
		}}
		if got, n := rewriteDefineFunctionWithRules(req, badForward); n != 0 || got != req {
			t.Fatalf("forward-slot forwarding = %d, want 0", n)
		}
	})

	t.Run("enforces alias safety when multiple old slots target one new slot", func(t *testing.T) {
		mergeRule := []ssaRewriteRule{{
			opNames: []string{"aten.relu.default"},
			match: func(g *ssaGraph, n *ssaNode) *ssaRewrite {
				if n.idx != 0 || len(g.nodes) < 2 || g.nodes[1].op.GetOp() != "aten.relu.default" {
					return nil
				}
				rw := g.newRewrite(n, n, &g.nodes[1])
				out := rw.emit(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(0)}}, m)[0]
				rw.replaceSlot(n.outputs[0], out)
				rw.replaceSlot(g.nodes[1].outputs[0], out)
				return rw
			},
		}}
		// Escaping both merged slots to OutputSlots must be rejected.
		escaped := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}},
				{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}},
			},
			OutputSlots: []uint32{1, 2},
			SlotMeta:    []*pb.SlotMeta{m, m, m},
		}
		if got, n := rewriteDefineFunctionWithRules(escaped, mergeRule); n != 0 || got != escaped {
			t.Fatalf("escaped multi-target merge = %d, want 0", n)
		}
		// Mutating one merged slot in place after a barrier must be rejected.
		mutated := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}},            // 1
				{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}},            // 2
				{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(1)}}, // 3 (mutates 1)
				{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(2)}},             // 4 (reads 2)
			},
			OutputSlots: []uint32{4},
			SlotMeta:    []*pb.SlotMeta{m, m, m, m, m},
		}
		if got, n := rewriteDefineFunctionWithRules(mutated, mergeRule); n != 0 || got != mutated {
			t.Fatalf("mutated multi-target merge = %d, want 0", n)
		}
		// Pure same-epoch consumers of both merged slots remain safe to merge.
		pureOnly := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}},           // 1
				{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}},           // 2
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(2)}}, // 3
			},
			OutputSlots: []uint32{3},
			SlotMeta:    []*pb.SlotMeta{m, m, m, m},
		}
		if got, n := rewriteDefineFunctionWithRules(pureOnly, mergeRule); n != 1 || len(got.GetOps()) != 2 {
			t.Fatalf("pure multi-target merge = (%d, len=%d), want (1, 2)", n, len(got.GetOps()))
		}
		// Canonical dtype aliases ("float" vs "float32") on aten.to.dtype remain may-alias.
		floatAlias := &pb.DefineFunctionRequest{
			NumInputs: 1,
			Ops: []*pb.FunctionOp{
				{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(0), {Kind: &pb.OpArg_DtypeVal{DtypeVal: "float32"}}}},
			},
			OutputSlots: []uint32{1},
			SlotMeta:    []*pb.SlotMeta{testSlotMeta("float", 2, 4), testSlotMeta("float32", 2, 4)},
		}
		g, ok := newSSAGraph(floatAlias)
		if !ok || !g.mayAliasNode(&g.nodes[0]) {
			t.Fatalf("expected float->float32 aten.to.dtype to remain mayAliasNode")
		}
	})
}

func TestSSAGraph_MultiOpMultiRuleAndCatalogGating(t *testing.T) {
	m := testSlotMeta("bfloat16", 2, 4)

	t.Run("multi-op chained replacement", func(t *testing.T) {
		req := &pb.DefineFunctionRequest{
			NumInputs:   1,
			Ops:         []*pb.FunctionOp{{Op: "aten.gelu.default", Args: []*pb.OpArg{slotArg(0)}, ProvenanceId: 1}},
			OutputSlots: []uint32{1},
			SlotMeta:    []*pb.SlotMeta{m, m},
			Provenance:  &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}}},
		}
		expand := []ssaRewriteRule{{
			opNames: []string{"aten.gelu.default"},
			match: func(g *ssaGraph, n *ssaNode) *ssaRewrite {
				in, _ := firstSlotArg(n.op)
				rw := g.newRewrite(n, n)
				t1 := rw.emit(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(in)}, ProvenanceId: 1}, m)
				t2 := rw.emit(&pb.FunctionOp{Op: "aten.mul.Scalar", Args: []*pb.OpArg{slotArg(t1[0]), fltArg(0.5)}, ProvenanceId: 1}, m)
				rw.replaceSlot(n.outputs[0], t2[0])
				return rw
			},
		}}
		got, n := rewriteDefineFunctionWithRules(req, expand)
		if n != 1 || len(got.GetOps()) != 2 || got.GetOps()[1].GetArgs()[0].GetValueSlot() != 1 ||
			!slices.Equal(got.GetOutputSlots(), []uint32{2}) || len(got.GetSlotMeta()) != 3 {
			t.Fatalf("n=%d ops=%v outputs=%v meta=%d", n, got.GetOps(), got.GetOutputSlots(), len(got.GetSlotMeta()))
		}
	})

	t.Run("chained fused_add_rmsnorm blocks fuse cleanly", func(t *testing.T) {
		w := testSlotMeta("bfloat16", 4)
		req := &pb.DefineFunctionRequest{
			NumInputs: 5,
			Ops: []*pb.FunctionOp{
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
				rmsNormOp(5, 2, 1e-6),
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(6), slotArg(3)}},
				rmsNormOp(7, 4, 1e-6),
			},
			OutputSlots: []uint32{8, 7},
			SlotMeta:    []*pb.SlotMeta{m, m, w, m, w, m, m, m, m},
		}
		got, fused := rewriteDefineFunction(req, "cuda:0")
		if fused != 2 || len(got.GetOps()) != 2 || got.GetOps()[1].GetArgs()[0].GetValueSlot() != 5 ||
			!slices.Equal(got.GetOutputSlots(), []uint32{7, 8}) {
			t.Fatalf("fused=%d ops=%v outputs=%v", fused, got.GetOps(), got.GetOutputSlots())
		}
	})

	t.Run("multi-rule convergence and catalog gating", func(t *testing.T) {
		req := &pb.DefineFunctionRequest{
			NumInputs:   1,
			Ops:         []*pb.FunctionOp{{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(0)}}},
			OutputSlots: []uint32{1},
			SlotMeta:    []*pb.SlotMeta{m, m},
		}
		orig := proto.CloneOf(req)
		rules := []ssaRewriteRule{
			unaryReplaceRule("aten.relu.default", "aten.silu.default"),
			unaryReplaceRule("aten.neg.default", "aten.relu.default"),
		}
		got, n := rewriteDefineFunctionWithRules(req, rules)
		if n != 2 || !proto.Equal(req, orig) || len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != "aten.silu.default" {
			t.Fatalf("n=%d ops=%v", n, got.GetOps())
		}
		gated := []ssaRewriteRule{{catalogOp: fusedAddRMSNormCatalogOp}, {}}
		if len(activeRewriteRulesForDevice("cuda:0", gated)) != 2 || len(activeRewriteRulesForDevice("cpu", gated)) != 1 {
			t.Fatalf("unexpected catalog gating results")
		}
	})
}

func TestSSAGraph_DefUseAndTransparentHelpers(t *testing.T) {
	fp8 := testSlotMeta("float8_e4m3fn", 4, 2)
	bf16 := testSlotMeta("bfloat16", 4, 2)
	req := &pb.DefineFunctionRequest{
		NumInputs: 2,
		Ops: []*pb.FunctionOp{
			{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(0), seqArg(intArg(4), intArg(2))}}, // 2
			{Op: "aten.contiguous.default", Args: []*pb.OpArg{slotArg(2)}},                         // 3
			{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(3)}},                              // 4
			{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(4), seqArg(intArg(4), intArg(2))}}, // 5
			{
				Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(5)},
				Kwargs: []*pb.NamedOpArg{
					{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "bfloat16"}}},
					{Name: "layout", Value: &pb.OpArg{Kind: &pb.OpArg_LayoutVal{LayoutVal: "strided"}}},
					{Name: "pin_memory", Value: &pb.OpArg{Kind: &pb.OpArg_BoolVal{BoolVal: false}}},
				},
			}, // 6: valid cast
			{
				Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(5)},
				Kwargs: []*pb.NamedOpArg{
					{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "bfloat16"}}},
					{Name: "pin_memory", Value: &pb.OpArg{Kind: &pb.OpArg_BoolVal{BoolVal: true}}},
				},
			}, // 7: pin_memory=true (reject)
			{
				Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(1)},
				Kwargs: []*pb.NamedOpArg{{Name: "device", Value: &pb.OpArg{Kind: &pb.OpArg_DeviceVal{DeviceVal: "cpu"}}}},
			}, // 8: cross-device (reject)
			{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(1)}}, // 9: barrier
			{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(6)}},            // 10: post-barrier
		},
		OutputSlots: []uint32{7, 8, 10},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("float8_e4m3fn", 2, 4), testSlotMeta("bfloat16", 2, 4),
			fp8, fp8, fp8, fp8, bf16, bf16, testSlotMeta("bfloat16", 2, 4), testSlotMeta("bfloat16", 2, 4), bf16,
		},
	}

	g, ok := newSSAGraph(req)
	if !ok {
		t.Fatalf("newSSAGraph failed")
	}
	preBarrier, postBarrier := &g.nodes[4], &g.nodes[8]

	if len(g.uses(5)) != 2 || len(g.uses(4)) != 1 || !g.isGraphOutput(10) || g.isGraphOutput(4) {
		t.Fatalf("unexpected def-use state")
	}
	if src, casts := g.stripTransparent(6, preBarrier, peelCasts); src != 5 || len(casts) != 1 || casts[0].idx != 4 {
		t.Fatalf("stripTransparent(6, pre, peelCasts) = (%d, len=%d), want (5, len=1)", src, len(casts))
	}
	if src, casts := g.stripTransparent(6, postBarrier, peelCasts); src != 6 || len(casts) != 0 {
		t.Fatalf("stripTransparent(6, post, peelCasts) = (%d, len=%d), want (6, len=0)", src, len(casts))
	}
	if _, casts := g.stripTransparent(7, preBarrier, peelCasts); len(casts) != 0 {
		t.Fatalf("stripTransparent(7, peelCasts) peeled pin_memory=true")
	}
	if _, casts := g.stripTransparent(8, preBarrier, peelCasts); len(casts) != 0 {
		t.Fatalf("stripTransparent(8, peelCasts) peeled cross-device _to_copy")
	}
	if base, peeled := g.stripTransparent(5, preBarrier, peelAliases); base != 3 || len(peeled) != 2 {
		t.Fatalf("stripTransparent(5, pre, peelAliases) = (%d, len=%d), want (3, len=2)", base, len(peeled))
	}
	if base, peeled := g.stripTransparent(5, postBarrier, peelAliases); base != 5 || len(peeled) != 0 {
		t.Fatalf("stripTransparent(5, post, peelAliases) = (%d, len=%d), want (5, len=0)", base, len(peeled))
	}
	if base, peeled := g.stripTransparent(5, preBarrier, peelViews); base != 0 || len(peeled) != 4 {
		t.Fatalf("stripTransparent(5, pre, peelViews) = (%d, len=%d), want (0, len=4)", base, len(peeled))
	}
	if base, peeled := g.stripTransparent(5, postBarrier, peelViews); base != 5 || len(peeled) != 0 {
		t.Fatalf("stripTransparent(5, post, peelViews) = (%d, len=%d), want (5, len=0)", base, len(peeled))
	}
	if base, peeled := g.stripTransparent(5, nil, peelShapes); base != 5 || len(peeled) != 0 {
		t.Fatalf("stripTransparent(5, nil, peelShapes) = (%d, len=%d), want fail-closed (5, len=0)", base, len(peeled))
	}
	if base, peeled := g.stripTransparent(5, preBarrier, peelCopies); base != 2 || len(peeled) != 3 {
		t.Fatalf("stripTransparent(5, pre, peelCopies) = (%d, len=%d), want (2, len=3)", base, len(peeled))
	}
	if base, peeled := g.stripTransparent(6, postBarrier, peelShapes); base != 6 || len(peeled) != 0 {
		t.Fatalf("stripTransparent(6, post, peelShapes) = (%d, len=%d), want (6, len=0)", base, len(peeled))
	}
	if base, peeled := g.stripTransparent(6, postBarrier, peelShapes|peelCrossBarrier); base != 0 || len(peeled) != 5 {
		t.Fatalf("stripTransparent(6, post, peelShapes|peelCrossBarrier) = (%d, len=%d), want (0, len=5)", base, len(peeled))
	}

	shapeReq := &pb.DefineFunctionRequest{
		NumInputs: 1,
		Ops: []*pb.FunctionOp{
			{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(0), intArg(0), intArg(2)}},            // 1: short end (reject)
			{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(0), intArg(3)}},                             // 2: out-of-bounds dim (reject)
			{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(0), seqArg(intArg(-1), intArg(4), intArg(2))}}, // 3: -1 on leading axis (reject)
			{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(0), seqArg(intArg(3), intArg(-1), intArg(2))}}, // 4: valid expand with -1
			{Op: "aten._unsafe_view.default", Args: []*pb.OpArg{slotArg(0), seqArg(intArg(4), intArg(2))}},       // 5: valid same-shape _unsafe_view
			{Op: "aten._unsafe_view.default", Args: []*pb.OpArg{slotArg(0), slotArg(0)}},                         // 6: non-sequence shape arg (reject)
			{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(5)}, Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "float32"}}}}},
		},
		OutputSlots: []uint32{1, 2, 3, 4, 5, 6, 7},
		SlotMeta: []*pb.SlotMeta{
			bf16, bf16, testSlotMeta("bfloat16", 4, 2, 1), testSlotMeta("bfloat16", 3, 4, 2),
			testSlotMeta("bfloat16", 3, 4, 2), bf16, bf16, testSlotMeta("float32", 4, 2),
		},
	}
	sg, ok := newSSAGraph(shapeReq)
	if !ok {
		t.Fatalf("newSSAGraph(shapeReq) failed")
	}
	for _, slot := range []uint32{1, 2, 3, 6} {
		if base, peeled := sg.stripTransparent(slot, nil, peelShapes|peelCrossBarrier); base != slot || len(peeled) != 0 {
			t.Fatalf("stripTransparent(slot=%d) = (%d, len=%d), want rejection", slot, base, len(peeled))
		}
	}
	if base, peeled := sg.stripTransparent(4, nil, peelShapes|peelCrossBarrier); base != 0 || len(peeled) != 1 {
		t.Fatalf("stripTransparent(slot=4) = (%d, len=%d), want (0, len=1)", base, len(peeled))
	}
	if base, peeled := sg.stripTransparent(7, &sg.nodes[6], peelFPCasts); base != 0 || len(peeled) != 2 {
		t.Fatalf("stripTransparent(slot=7, peelFPCasts) = (%d, len=%d), want (0, len=2)", base, len(peeled))
	}
	if base, peeled := g.stripTransparent(6, preBarrier, peelFPCasts); base != 6 || len(peeled) != 0 {
		t.Fatalf("stripTransparent(slot=6, peelFPCasts) = (%d, len=%d), want stop at float8_e4m3fn cast", base, len(peeled))
	}
}

func TestSSARewriter_MultiRuleAttribution(t *testing.T) {
	bf16 := testSlotMeta("bfloat16", 2, 4)
	// Graph: neg(x) -> relu -> neg(y) -> silu, where:
	//   - rule_b rewrites aten.neg.default -> aten.relu.default (fires twice in pass 1)
	//   - rule_unused never fires
	//   - rule_a rewrites aten.relu.default(aten.relu.default(z)) -> aten.gelu.default(z)
	//     (fires once in pass 2 after rule_b turns neg(x) into relu(x))
	// Summary must preserve registration order: rule_a (1), rule_b (2), omitting rule_unused.
	req := &pb.DefineFunctionRequest{
		SessionId: "sess-attr",
		Name:      "multi_rule",
		NumInputs: 2,
		Ops: []*pb.FunctionOp{
			{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(0)}},  // 2
			{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(2)}}, // 3
			{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(1)}},  // 4
			{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(4)}}, // 5
		},
		OutputSlots: []uint32{3, 5},
		SlotMeta:    []*pb.SlotMeta{bf16, bf16, bf16, bf16, bf16, bf16},
	}

	rules := []ssaRewriteRule{
		{
			name:    "collapse_double_relu",
			opNames: []string{"aten.relu.default"},
			match: func(g *ssaGraph, n *ssaNode) *ssaRewrite {
				inSlot, ok := firstSlotArg(n.op)
				if !ok {
					return nil
				}
				prod := g.producer(inSlot)
				if prod == nil || prod.op.GetOp() != "aten.relu.default" {
					return nil
				}
				baseSlot, ok := firstSlotArg(prod.op)
				if !ok {
					return nil
				}
				rw := g.newRewrite(n, prod, n)
				outs := rw.emit(&pb.FunctionOp{Op: "aten.gelu.default", Args: []*pb.OpArg{slotArg(baseSlot)}}, g.meta(n.outputs[0]))
				rw.replaceSlot(n.outputs[0], outs[0])
				return rw
			},
		},
		{
			name:    "unfired_rule",
			opNames: []string{"aten.sqrt.default"},
			match:   func(*ssaGraph, *ssaNode) *ssaRewrite { return nil },
		},
		{
			name:    "neg_to_relu",
			opNames: []string{"aten.neg.default"},
			match: func(g *ssaGraph, n *ssaNode) *ssaRewrite {
				inSlot, ok := firstSlotArg(n.op)
				if !ok {
					return nil
				}
				rw := g.newRewrite(n, n)
				outs := rw.emit(&pb.FunctionOp{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(inSlot)}}, g.meta(n.outputs[0]))
				rw.replaceSlot(n.outputs[0], outs[0])
				return rw
			},
		},
	}

	got, summary := rewriteDefineFunctionWithRuleSummary(req, rules)
	wantSummary := []*pb.FunctionRewriteRuleInfo{
		{Rule: "collapse_double_relu", AppliedCount: 1},
		{Rule: "neg_to_relu", AppliedCount: 2},
	}
	if len(summary) != len(wantSummary) {
		t.Fatalf("summary = %v, want %v", summary, wantSummary)
	}
	for i := range wantSummary {
		if !proto.Equal(summary[i], wantSummary[i]) {
			t.Fatalf("summary[%d] = %v, want %v", i, summary[i], wantSummary[i])
		}
	}
	if gotTotal := countRewrites(summary); gotTotal != 3 {
		t.Fatalf("countRewrites(summary) = %d, want 3", gotTotal)
	}
	if len(got.GetOps()) != 3 || got.GetOps()[0].GetOp() != "aten.gelu.default" {
		t.Fatalf("rewritten ops = %v, want gelu + relu + silu", got.GetOps())
	}
}

func TestSSARewriter_IsolatedAliasOfFresh(t *testing.T) {
	rule := ssaRewriteRule{
		opNames: []string{"aten.squeeze.dim"},
		match: func(g *ssaGraph, sq *ssaNode) *ssaRewrite {
			src, ok := firstSlotArg(sq.op)
			if !ok {
				return nil
			}
			rw := g.newRewrite(sq, sq)
			out := rw.emit(&pb.FunctionOp{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}}, g.meta(sq.outputs[0]))[0]
			rw.replaceSlot(sq.outputs[0], out)
			_ = src
			return rw
		},
	}

	// Fresh producer (bmm -> slot 2) solely consumed by squeeze (-> slot 3, graph output): allowed.
	freshReq := &pb.DefineFunctionRequest{
		NumInputs: 2,
		Ops: []*pb.FunctionOp{
			{Op: "aten.bmm.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
			{Op: "aten.squeeze.dim", Args: []*pb.OpArg{slotArg(2), {Kind: &pb.OpArg_IntVal{IntVal: -1}}}},
		},
		OutputSlots: []uint32{3},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 4, 8, 16), testSlotMeta("bfloat16", 4, 16, 1),
			testSlotMeta("bfloat16", 4, 8, 1), testSlotMeta("bfloat16", 4, 8),
		},
	}
	if got, n := rewriteDefineFunctionWithRules(freshReq, []ssaRewriteRule{rule}); n != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != "aten.relu.default" {
		t.Fatalf("isolated fresh alias: rewrites=%d ops=%v, want 1 relu", n, got.GetOps())
	}

	// Same graph, but bmm output (slot 2) also escapes as a graph output: rejected to preserve aliasing.
	escapingReq := proto.CloneOf(freshReq)
	escapingReq.OutputSlots = []uint32{2, 3}
	if _, n := rewriteDefineFunctionWithRules(escapingReq, []ssaRewriteRule{rule}); n != 0 {
		t.Fatalf("escaping fresh producer must reject alias replacement, got rewrites=%d", n)
	}

	// Squeeze wrapping a function input (slot 0): rejected to preserve input aliasing.
	inputAliasReq := &pb.DefineFunctionRequest{
		NumInputs: 1,
		Ops: []*pb.FunctionOp{
			{Op: "aten.squeeze.dim", Args: []*pb.OpArg{slotArg(0), {Kind: &pb.OpArg_IntVal{IntVal: -1}}}},
		},
		OutputSlots: []uint32{1},
		SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 4, 8, 1), testSlotMeta("bfloat16", 4, 8)},
	}
	if _, n := rewriteDefineFunctionWithRules(inputAliasReq, []ssaRewriteRule{rule}); n != 0 {
		t.Fatalf("input alias at graph output must be rejected, got rewrites=%d", n)
	}

	// Emitting an impure op (not in pureOps) must be rejected by isolatedAliasOfFresh.
	impureRule := ssaRewriteRule{
		opNames: []string{"aten.squeeze.dim"},
		match: func(g *ssaGraph, sq *ssaNode) *ssaRewrite {
			rw := g.newRewrite(sq, sq)
			out := rw.emit(&pb.FunctionOp{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}, g.meta(sq.outputs[0]))[0]
			rw.replaceSlot(sq.outputs[0], out)
			return rw
		},
	}
	if _, n := rewriteDefineFunctionWithRules(freshReq, []ssaRewriteRule{impureRule}); n != 0 {
		t.Fatalf("impure emitted op must be rejected by isolatedAliasOfFresh, got rewrites=%d", n)
	}

	// Merging two escaping isolated fresh aliases into one newSlot must be rejected (targetCount > 1).
	twoFreshReq := &pb.DefineFunctionRequest{
		NumInputs: 2,
		Ops: []*pb.FunctionOp{
			{Op: "aten.bmm.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
			{Op: "aten.squeeze.dim", Args: []*pb.OpArg{slotArg(2), {Kind: &pb.OpArg_IntVal{IntVal: -1}}}},
			{Op: "aten.bmm.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
			{Op: "aten.squeeze.dim", Args: []*pb.OpArg{slotArg(4), {Kind: &pb.OpArg_IntVal{IntVal: -1}}}},
		},
		OutputSlots: []uint32{3, 5},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 4, 8, 16), testSlotMeta("bfloat16", 4, 16, 1),
			testSlotMeta("bfloat16", 4, 8, 1), testSlotMeta("bfloat16", 4, 8),
			testSlotMeta("bfloat16", 4, 8, 1), testSlotMeta("bfloat16", 4, 8),
		},
	}
	mergeRule := ssaRewriteRule{
		opNames: []string{"aten.squeeze.dim"},
		match: func(g *ssaGraph, sq *ssaNode) *ssaRewrite {
			if sq.idx != 1 {
				return nil
			}
			rw := g.newRewrite(sq, sq, &g.nodes[3])
			out := rw.emit(&pb.FunctionOp{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}}, g.meta(sq.outputs[0]))[0]
			rw.replaceSlot(sq.outputs[0], out)
			rw.replaceSlot(g.nodes[3].outputs[0], out)
			return rw
		},
	}
	if _, n := rewriteDefineFunctionWithRules(twoFreshReq, []ssaRewriteRule{mergeRule}); n != 0 {
		t.Fatalf("merging two escaping isolated fresh aliases into one slot must be rejected, got rewrites=%d", n)
	}

	// Emitting an isolated reshape over a fresh op is allowed, while reshaping an existing input is rejected.
	reshapeFreshRule := ssaRewriteRule{
		opNames: []string{"aten.squeeze.dim"},
		match: func(g *ssaGraph, sq *ssaNode) *ssaRewrite {
			rw := g.newRewrite(sq, sq)
			fresh := rw.emit(&pb.FunctionOp{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}}, testSlotMeta("bfloat16", 2, 2, 8))[0]
			out := rw.emit(&pb.FunctionOp{Op: "aten.reshape.default", Args: []*pb.OpArg{slotArg(fresh), intSeqOpArg([]int64{4, 8})}}, g.meta(sq.outputs[0]))[0]
			rw.replaceSlot(sq.outputs[0], out)
			return rw
		},
	}
	if got, n := rewriteDefineFunctionWithRules(freshReq, []ssaRewriteRule{reshapeFreshRule}); n != 1 || len(got.GetOps()) != 2 {
		t.Fatalf("isolated reshape of fresh op: rewrites=%d ops=%v, want 1 rewrite and 2 ops", n, got.GetOps())
	}
	reshapeInputRule := ssaRewriteRule{
		opNames: []string{"aten.squeeze.dim"},
		match: func(g *ssaGraph, sq *ssaNode) *ssaRewrite {
			rw := g.newRewrite(sq, sq)
			out := rw.emit(&pb.FunctionOp{Op: "aten.reshape.default", Args: []*pb.OpArg{slotArg(0), intSeqOpArg([]int64{4, 8})}}, g.meta(sq.outputs[0]))[0]
			rw.replaceSlot(sq.outputs[0], out)
			return rw
		},
	}
	if _, n := rewriteDefineFunctionWithRules(freshReq, []ssaRewriteRule{reshapeInputRule}); n != 0 {
		t.Fatalf("reshape of existing input must be rejected by isolatedAliasOfFresh, got rewrites=%d", n)
	}
}

func makeNestedWhileLoopReq(depth int, matchAtDepth int) *pb.DefineFunctionRequest {
	m := testSlotMeta("bfloat16", 2, 4)
	boolMeta := testSlotMeta("bool")
	condSub := func() *pb.FunctionSubgraph {
		return &pb.FunctionSubgraph{
			NumInputs: 2,
			Ops: []*pb.FunctionOp{
				{Op: "aten.lt.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(1)}},
			},
			OutputSlots: []uint32{2},
			SlotMeta:    []*pb.SlotMeta{m, boolMeta, boolMeta},
		}
	}
	var buildBody func(curDepth int) *pb.FunctionSubgraph
	buildBody = func(curDepth int) *pb.FunctionSubgraph {
		ops := []*pb.FunctionOp{}
		meta := []*pb.SlotMeta{m, boolMeta}
		cur := uint32(0)
		if curDepth == matchAtDepth || matchAtDepth < 0 {
			ops = append(ops, &pb.FunctionOp{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(cur)}})
			cur = uint32(len(meta))
			meta = append(meta, m)
		}
		if curDepth < depth {
			ops = append(ops, &pb.FunctionOp{
				WhileLoop: &pb.WhileLoopOp{
					Cond:           condSub(),
					Body:           buildBody(curDepth + 1),
					CarriedSlots:   []uint32{cur},
					InvariantSlots: []uint32{1},
				},
			})
			cur = uint32(len(meta))
			meta = append(meta, m)
		}
		return &pb.FunctionSubgraph{
			NumInputs:   2,
			Ops:         ops,
			OutputSlots: []uint32{cur},
			SlotMeta:    meta,
		}
	}
	return &pb.DefineFunctionRequest{
		SessionId: "sess-while-nested",
		Name:      "nested_while",
		NumInputs: 2,
		Ops: []*pb.FunctionOp{
			{
				WhileLoop: &pb.WhileLoopOp{
					Cond:           condSub(),
					Body:           buildBody(1),
					CarriedSlots:   []uint32{0},
					InvariantSlots: []uint32{1},
				},
			},
		},
		OutputSlots: []uint32{2},
		SlotMeta:    []*pb.SlotMeta{m, boolMeta, m},
	}
}

func TestSSARewriter_WhileLoopSubgraphs(t *testing.T) {
	t.Run("rewrites_body_gqa_moe_and_fp8_preserving_loop_and_bound_inputs", func(t *testing.T) {
		// Build a loop body containing GQA attention, MoE topk+softmax, and
		// FP8 block-indexed matvec patterns using carried and bound-invariant slots.
		body := newGQAGraphBuilder("decode_body")
		// Carried inputs (0..3): step, q, moe_weights, fp8_out.
		bStep := body.input("int64", 1)
		bQ := body.input("bfloat16", 1, 8, 1, 64)
		body.input("bfloat16", 4, 4)
		body.input("bfloat16", 4, 128)
		// Invariant inputs (4..11): k_cache, v_cache, limit, logits, x, bound(w_fp8, w_scale, expert_ids).
		bK := body.input("bfloat16", 1, 2, 16, 64)
		bV := body.input("bfloat16", 1, 2, 16, 64)
		body.input("int64", 1)
		bLogits := body.input("bfloat16", 4, 16)
		bX := body.input("bfloat16", 4, 256)
		bW := body.input("float8_e4m3fn", 8, 128, 256)
		bScale := body.input("float32", 8, 1, 2)
		bExpertIDs := body.input("int64", 4)

		stepNext := body.op("aten.add.Scalar", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(bStep), intArg(1)})

		// GQA attention pattern (provenance 1).
		mask := body.causalMask(bStep, 1, 16)
		qNext := body.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 8, 1, 64),
			[]*pb.OpArg{slotArg(bQ), slotArg(bK), slotArg(bV)},
			&pb.NamedOpArg{Name: "attn_mask", Value: slotArg(mask)},
			&pb.NamedOpArg{Name: "dropout_p", Value: fltArg(0)},
			&pb.NamedOpArg{Name: "is_causal", Value: boolArg(false)},
			&pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)},
		)
		body.req.Ops[len(body.req.Ops)-1].ProvenanceId = 1

		// MoE topk+softmax pattern (provenance 2).
		logitsFP32 := body.op("aten._to_copy.default", testSlotMeta("float32", 4, 16),
			[]*pb.OpArg{slotArg(bLogits)}, &pb.NamedOpArg{Name: "dtype", Value: dtArg("float32")})
		probs := body.op("aten._softmax.default", testSlotMeta("float32", 4, 16),
			[]*pb.OpArg{slotArg(logitsFP32), intArg(-1), boolArg(false)})
		topkSlot := uint32(len(body.req.SlotMeta))
		body.req.Ops = append(body.req.Ops, &pb.FunctionOp{
			Op:            "aten.topk.default",
			UnpackOutputs: 2,
			Args:          []*pb.OpArg{slotArg(probs), intArg(4), intArg(-1)},
			ProvenanceId:  2,
		})
		body.req.SlotMeta = append(body.req.SlotMeta, testSlotMeta("float32", 4, 4), testSlotMeta("int64", 4, 4))
		denom := body.op("aten.sum.dim_IntList", testSlotMeta("float32", 4, 1),
			[]*pb.OpArg{slotArg(topkSlot), seqArg(intArg(-1)), boolArg(true)})
		normW := body.op("aten.div.Tensor", testSlotMeta("float32", 4, 4),
			[]*pb.OpArg{slotArg(topkSlot), slotArg(denom)})
		moeNext := body.op("aten.to.dtype", testSlotMeta("bfloat16", 4, 4),
			[]*pb.OpArg{slotArg(normW), dtArg("bfloat16")})

		// FP8 block-indexed matvec pattern (provenance 3).
		wCast := body.op("aten._to_copy.default", testSlotMeta("bfloat16", 8, 128, 256),
			[]*pb.OpArg{slotArg(bW)}, &pb.NamedOpArg{Name: "dtype", Value: dtArg("bfloat16")})
		wView := body.op("aten.reshape.default", testSlotMeta("bfloat16", 8, 1, 128, 2, 128),
			[]*pb.OpArg{slotArg(wCast), intSeqArg(8, 1, 128, 2, 128)})
		sCast := body.op("aten._to_copy.default", testSlotMeta("bfloat16", 8, 1, 2),
			[]*pb.OpArg{slotArg(bScale)}, &pb.NamedOpArg{Name: "dtype", Value: dtArg("bfloat16")})
		sView := body.op("aten.reshape.default", testSlotMeta("bfloat16", 8, 1, 1, 2, 1),
			[]*pb.OpArg{slotArg(sCast), intSeqArg(8, 1, 1, 2, 1)})
		wScaled := body.op("aten.mul.Tensor", testSlotMeta("bfloat16", 8, 1, 128, 2, 128),
			[]*pb.OpArg{slotArg(wView), slotArg(sView)})
		wAll := body.op("aten.reshape.default", testSlotMeta("bfloat16", 8, 128, 256),
			[]*pb.OpArg{slotArg(wScaled), intSeqArg(8, 128, 256)})
		wSel := body.op("aten.index.Tensor", testSlotMeta("bfloat16", 4, 128, 256),
			[]*pb.OpArg{slotArg(wAll), seqArg(slotArg(bExpertIDs))})
		wT := body.op("aten.transpose.int", testSlotMeta("bfloat16", 4, 256, 128),
			[]*pb.OpArg{slotArg(wSel), intArg(1), intArg(2)})
		x3 := body.op("aten.unsqueeze.default", testSlotMeta("bfloat16", 4, 1, 256),
			[]*pb.OpArg{slotArg(bX), intArg(1)})
		bm := body.op("aten.bmm.default", testSlotMeta("bfloat16", 4, 1, 128),
			[]*pb.OpArg{slotArg(x3), slotArg(wT)})
		body.req.Ops[len(body.req.Ops)-1].ProvenanceId = 3
		fp8Next := body.op("aten.squeeze.dim", testSlotMeta("bfloat16", 4, 128),
			[]*pb.OpArg{slotArg(bm), intArg(1)})

		bodySub := &pb.FunctionSubgraph{
			NumInputs:   12,
			Ops:         body.req.Ops,
			OutputSlots: []uint32{stepNext, qNext, moeNext, fp8Next},
			SlotMeta:    body.req.SlotMeta,
		}
		condMeta := append(slices.Clone(body.req.SlotMeta[:12]), testSlotMeta("bool", 1), testSlotMeta("bool"))
		condSub := &pb.FunctionSubgraph{
			NumInputs: 12,
			Ops: []*pb.FunctionOp{
				{Op: "aten.lt.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(6)}},
				{Op: "aten.squeeze.dim", Args: []*pb.OpArg{slotArg(12), intArg(0)}},
			},
			OutputSlots: []uint32{13},
			SlotMeta:    condMeta,
		}

		// Outer graph has 9 dynamic inputs + 3 bound input handles = 12 input slots,
		// followed by the WhileLoopOp producing 4 carried outputs (slots 12..15).
		outerMeta := append(slices.Clone(body.req.SlotMeta[:12]),
			body.req.SlotMeta[0], body.req.SlotMeta[1], body.req.SlotMeta[2], body.req.SlotMeta[3])
		req := &pb.DefineFunctionRequest{
			SessionId:         "sess-while-decode",
			Name:              "while_decode",
			NumInputs:         9,
			BoundInputHandles: []uint64{101, 102, 103},
			Ops: []*pb.FunctionOp{
				{
					WhileLoop: &pb.WhileLoopOp{
						Cond:           condSub,
						Body:           bodySub,
						CarriedSlots:   []uint32{0, 1, 2, 3},
						InvariantSlots: []uint32{4, 5, 6, 7, 8, 9, 10, 11},
						MaxIterations:  64,
					},
				},
			},
			OutputSlots: []uint32{12, 13, 14, 15},
			Compile:     true,
			CompileMode: "reduce-overhead",
			SlotMeta:    outerMeta,
			Provenance:  testProvenance(),
		}
		orig := proto.CloneOf(req)

		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !proto.Equal(req, orig) {
			t.Fatalf("rewriteDefineFunctionForDevice mutated caller request")
		}
		wantSummary := []*pb.FunctionRewriteRuleInfo{
			{Rule: fp8BlockIndexedMatvecRuleName, AppliedCount: 1},
			{Rule: gqaAttentionRuleName, AppliedCount: 1},
			{Rule: moeTopKSoftmaxRuleName, AppliedCount: 1},
		}
		if len(summary) != len(wantSummary) {
			t.Fatalf("summary = %v, want %v", summary, wantSummary)
		}
		for i := range wantSummary {
			if !proto.Equal(summary[i], wantSummary[i]) {
				t.Fatalf("summary[%d] = %v, want %v", i, summary[i], wantSummary[i])
			}
		}
		if !slices.Equal(got.GetBoundInputHandles(), []uint64{101, 102, 103}) ||
			!slices.Equal(got.GetOutputSlots(), []uint32{12, 13, 14, 15}) ||
			got.GetCompileMode() != "reduce-overhead" {
			t.Fatalf("outer metadata changed: bound=%v outputs=%v mode=%q",
				got.GetBoundInputHandles(), got.GetOutputSlots(), got.GetCompileMode())
		}
		wl := got.GetOps()[0].GetWhileLoop()
		if !slices.Equal(wl.GetCarriedSlots(), []uint32{0, 1, 2, 3}) ||
			!slices.Equal(wl.GetInvariantSlots(), []uint32{4, 5, 6, 7, 8, 9, 10, 11}) ||
			wl.GetMaxIterations() != 64 {
			t.Fatalf("while_loop attributes changed: carried=%v invariant=%v max_iter=%d",
				wl.GetCarriedSlots(), wl.GetInvariantSlots(), wl.GetMaxIterations())
		}
		gotBody := wl.GetBody()
		wantBodyOps := []string{"aten.add.Scalar", gqaAttentionWorkerOp, moeTopKSoftmaxWorkerOp, fp8BlockIndexedMatvecWorkerOp}
		if len(gotBody.GetOps()) != len(wantBodyOps) {
			t.Fatalf("rewritten body ops = %v, want %v", gotBody.GetOps(), wantBodyOps)
		}
		for i, wantOp := range wantBodyOps {
			if gotBody.GetOps()[i].GetOp() != wantOp {
				t.Fatalf("body.ops[%d] = %q, want %q", i, gotBody.GetOps()[i].GetOp(), wantOp)
			}
		}
		if gotBody.GetOps()[1].GetProvenanceId() != 1 ||
			gotBody.GetOps()[2].GetProvenanceId() != 2 ||
			gotBody.GetOps()[3].GetProvenanceId() != 3 {
			t.Fatalf("body provenance IDs = (%d, %d, %d), want (1, 2, 3)",
				gotBody.GetOps()[1].GetProvenanceId(),
				gotBody.GetOps()[2].GetProvenanceId(),
				gotBody.GetOps()[3].GetProvenanceId())
		}
		// 12 inputs + 1 (add) + 1 (gqa) + 2 (moe unpack=2) + 1 (fp8) = 17 local slots.
		if len(gotBody.GetSlotMeta()) != 17 || !slices.Equal(gotBody.GetOutputSlots(), []uint32{12, 13, 14, 16}) {
			t.Fatalf("body slot_meta=%d outputs=%v, want 17 and [12 13 14 16]",
				len(gotBody.GetSlotMeta()), gotBody.GetOutputSlots())
		}
	})

	t.Run("rewrites_outer_cond_and_body_remapping_loop_slots_across_barrier", func(t *testing.T) {
		m := testSlotMeta("bfloat16", 2, 4)
		w := testSlotMeta("bfloat16", 4)
		bMeta := testSlotMeta("bool")
		// Outer: add(0, 1) -> 4; rms_norm(4, 2) -> 5; while_loop(carried=[5], inv=[3, 2]) -> 6;
		// add(6, 4) -> 7 (does NOT fuse with op 0 across loop); rms_norm(7, 2) -> 8.
		req := &pb.DefineFunctionRequest{
			NumInputs: 4, // 0: x, 1: res, 2: weight, 3: flag
			Ops: []*pb.FunctionOp{
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}, // 4
				rmsNormOp(4, 2, 1e-6), // 5
				{
					WhileLoop: &pb.WhileLoopOp{
						Cond: &pb.FunctionSubgraph{
							NumInputs: 3,
							Ops: []*pb.FunctionOp{
								{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(0)}},          // 3
								{Op: "aten.gt.Scalar", Args: []*pb.OpArg{slotArg(3), intArg(0)}}, // 4
							},
							OutputSlots: []uint32{4},
							SlotMeta:    []*pb.SlotMeta{m, bMeta, w, m, bMeta},
						},
						Body: &pb.FunctionSubgraph{
							NumInputs: 3,
							Ops: []*pb.FunctionOp{
								{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(0)}}, // 3
								rmsNormOp(3, 2, 1e-6), // 4
							},
							OutputSlots: []uint32{4},
							SlotMeta:    []*pb.SlotMeta{m, bMeta, w, m, m},
						},
						CarriedSlots:   []uint32{5},
						InvariantSlots: []uint32{3, 2},
					},
				}, // 6
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(6), slotArg(4)}}, // 7
				rmsNormOp(7, 2, 1e-6), // 8
			},
			OutputSlots: []uint32{8},
			SlotMeta:    []*pb.SlotMeta{m, m, w, bMeta, m, m, m, m, m},
		}
		idx := slices.IndexFunc(defaultRewriteRules, func(r ssaRewriteRule) bool { return r.name == fusedAddRMSNormRuleName })
		if idx < 0 {
			t.Fatalf("missing built-in rule %q", fusedAddRMSNormRuleName)
		}
		negRule := unaryReplaceRule("aten.neg.default", "aten.relu.default")
		negRule.name = "neg_to_relu"
		rules := []ssaRewriteRule{defaultRewriteRules[idx], negRule}

		got, summary := rewriteDefineFunctionWithRuleSummary(req, rules)
		wantSummary := []*pb.FunctionRewriteRuleInfo{
			{Rule: fusedAddRMSNormRuleName, AppliedCount: 3},
			{Rule: "neg_to_relu", AppliedCount: 1},
		}
		if len(summary) != len(wantSummary) || !proto.Equal(summary[0], wantSummary[0]) || !proto.Equal(summary[1], wantSummary[1]) {
			t.Fatalf("summary = %v, want %v", summary, wantSummary)
		}
		// Pre-loop fused_add_rmsnorm outputs (normed=4, hidden=5), so WhileLoopOp's
		// carried_slots must remap from 5 -> 4, and post-loop fused_add_rmsnorm must
		// read (loopOut=6, hidden=5).
		if len(got.GetOps()) != 3 || got.GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp ||
			got.GetOps()[2].GetOp() != fusedAddRMSNormWorkerOp {
			t.Fatalf("outer ops = %v", got.GetOps())
		}
		wl := got.GetOps()[1].GetWhileLoop()
		if !slices.Equal(wl.GetCarriedSlots(), []uint32{4}) || !slices.Equal(wl.GetInvariantSlots(), []uint32{3, 2}) {
			t.Fatalf("remapped loop slots = (carried=%v, inv=%v), want ([4], [3 2])",
				wl.GetCarriedSlots(), wl.GetInvariantSlots())
		}
		if wl.GetCond().GetOps()[0].GetOp() != "aten.relu.default" ||
			len(wl.GetBody().GetOps()) != 1 || wl.GetBody().GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp {
			t.Fatalf("unexpected rewritten subgraphs: cond=%v body=%v", wl.GetCond().GetOps(), wl.GetBody().GetOps())
		}
		if got.GetOps()[2].GetArgs()[0].GetValueSlot() != 6 || got.GetOps()[2].GetArgs()[1].GetValueSlot() != 5 {
			t.Fatalf("post-loop args = %v, want [6, 5]", got.GetOps()[2].GetArgs())
		}

		// Verify WhileLoopOp acts as a mutation barrier preventing fusion across it.
		acrossBarrier := &pb.DefineFunctionRequest{
			NumInputs: 4,
			Ops: []*pb.FunctionOp{
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}, // 4
				{
					WhileLoop: &pb.WhileLoopOp{
						Cond: &pb.FunctionSubgraph{
							NumInputs:   2,
							Ops:         []*pb.FunctionOp{{Op: "aten.lt.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(1)}}},
							OutputSlots: []uint32{2},
							SlotMeta:    []*pb.SlotMeta{m, bMeta, bMeta},
						},
						Body: &pb.FunctionSubgraph{
							NumInputs:   2,
							OutputSlots: []uint32{0},
							SlotMeta:    []*pb.SlotMeta{m, bMeta},
						},
						CarriedSlots:   []uint32{0},
						InvariantSlots: []uint32{3},
					},
				}, // 5
				rmsNormOp(4, 2, 1e-6), // 6
			},
			OutputSlots: []uint32{5, 6},
			SlotMeta:    []*pb.SlotMeta{m, m, w, bMeta, m, m, m},
		}
		if gotBarrier, n := rewriteDefineFunctionWithRules(acrossBarrier, []ssaRewriteRule{defaultRewriteRules[idx]}); n != 0 || gotBarrier != acrossBarrier {
			t.Fatalf("fusion across WhileLoopOp barrier = %d, want 0", n)
		}
	})

	t.Run("nested_while_loops_and_max_depth_16", func(t *testing.T) {
		rule := unaryReplaceRule("aten.neg.default", "aten.relu.default")
		rule.name = "neg_to_relu"
		rules := []ssaRewriteRule{rule}

		// Nested depth=2 with rewrites at both depth 1 and depth 2.
		got2, summary2 := rewriteDefineFunctionWithRuleSummary(makeNestedWhileLoopReq(2, -1), rules)
		if countRewrites(summary2) != 2 {
			t.Fatalf("depth=2 rewrites = %d, want 2", countRewrites(summary2))
		}
		innerBody := got2.GetOps()[0].GetWhileLoop().GetBody().GetOps()[1].GetWhileLoop().GetBody()
		if innerBody.GetOps()[0].GetOp() != "aten.relu.default" {
			t.Fatalf("nested depth=2 body op = %q, want aten.relu.default", innerBody.GetOps()[0].GetOp())
		}

		// Exactly maxSubgraphDepth (16) rewrites the innermost body cleanly.
		got16, n16 := rewriteDefineFunctionWithRules(makeNestedWhileLoopReq(maxSubgraphDepth, maxSubgraphDepth), rules)
		if n16 != 1 || got16 == nil {
			t.Fatalf("depth=%d rewrites = %d, want 1", maxSubgraphDepth, n16)
		}

		// Depth > maxSubgraphDepth (17) fails closed safely on the too-deep subgraph.
		req17 := makeNestedWhileLoopReq(maxSubgraphDepth+1, maxSubgraphDepth+1)
		orig17 := proto.CloneOf(req17)
		if got17, n17 := rewriteDefineFunctionWithRules(req17, rules); n17 != 0 || got17 != req17 || !proto.Equal(req17, orig17) {
			t.Fatalf("depth=%d rewrites = %d samePtr=%v, want 0 and untouched", maxSubgraphDepth+1, n17, got17 == req17)
		}
	})

	t.Run("invalid_subgraphs_fail_closed_without_aborting_valid_siblings", func(t *testing.T) {
		m := testSlotMeta("bfloat16", 2, 4)
		bMeta := testSlotMeta("bool")
		rule := unaryReplaceRule("aten.neg.default", "aten.relu.default")
		rule.name = "neg_to_relu"
		rules := []ssaRewriteRule{rule}

		validCond := func() *pb.FunctionSubgraph {
			return &pb.FunctionSubgraph{
				NumInputs:   2,
				Ops:         []*pb.FunctionOp{{Op: "aten.lt.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(1)}}},
				OutputSlots: []uint32{2},
				SlotMeta:    []*pb.SlotMeta{m, bMeta, bMeta},
			}
		}
		validBody := func() *pb.FunctionSubgraph {
			return &pb.FunctionSubgraph{
				NumInputs:   2,
				Ops:         []*pb.FunctionOp{{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(0)}}},
				OutputSlots: []uint32{2},
				SlotMeta:    []*pb.SlotMeta{m, bMeta, m},
			}
		}

		// Invalid cond (wrong SlotMeta length) + valid body: cond stays untouched, body rewrites.
		invalidCond := &pb.FunctionSubgraph{
			NumInputs:   2,
			Ops:         []*pb.FunctionOp{{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(0)}}},
			OutputSlots: []uint32{2},
			SlotMeta:    []*pb.SlotMeta{m}, // truncated
		}
		reqMixed := &pb.DefineFunctionRequest{
			NumInputs: 2,
			Ops: []*pb.FunctionOp{{
				WhileLoop: &pb.WhileLoopOp{
					Cond:           invalidCond,
					Body:           validBody(),
					CarriedSlots:   []uint32{0},
					InvariantSlots: []uint32{1},
				},
			}},
			OutputSlots: []uint32{2},
			SlotMeta:    []*pb.SlotMeta{m, bMeta, m},
		}
		origMixed := proto.CloneOf(reqMixed)
		gotMixed, nMixed := rewriteDefineFunctionWithRules(reqMixed, rules)
		if nMixed != 1 || !proto.Equal(reqMixed, origMixed) {
			t.Fatalf("mixed invalid cond + valid body: rewrites=%d, want 1", nMixed)
		}
		gotWL := gotMixed.GetOps()[0].GetWhileLoop()
		if !proto.Equal(gotWL.GetCond(), invalidCond) || gotWL.GetBody().GetOps()[0].GetOp() != "aten.relu.default" {
			t.Fatalf("expected invalid cond untouched and valid body rewritten: cond=%v body=%v", gotWL.GetCond(), gotWL.GetBody())
		}

		// Two sibling WhileLoopOps: first has invalid body (out-of-range provenance), second is valid.
		invalidProvBody := validBody()
		invalidProvBody.Ops[0].ProvenanceId = 99
		reqSiblings := &pb.DefineFunctionRequest{
			NumInputs: 2,
			Ops: []*pb.FunctionOp{
				{
					WhileLoop: &pb.WhileLoopOp{
						Cond:           validCond(),
						Body:           invalidProvBody,
						CarriedSlots:   []uint32{0},
						InvariantSlots: []uint32{1},
					},
				},
				{
					WhileLoop: &pb.WhileLoopOp{
						Cond:           validCond(),
						Body:           validBody(),
						CarriedSlots:   []uint32{2},
						InvariantSlots: []uint32{1},
					},
				},
			},
			OutputSlots: []uint32{3},
			SlotMeta:    []*pb.SlotMeta{m, bMeta, m, m},
		}
		gotSib, nSib := rewriteDefineFunctionWithRules(reqSiblings, rules)
		if nSib != 1 ||
			!proto.Equal(gotSib.GetOps()[0].GetWhileLoop().GetBody(), invalidProvBody) ||
			gotSib.GetOps()[1].GetWhileLoop().GetBody().GetOps()[0].GetOp() != "aten.relu.default" {
			t.Fatalf("sibling isolation failed: n=%d op0=%v op1=%v",
				nSib, gotSib.GetOps()[0].GetWhileLoop().GetBody(), gotSib.GetOps()[1].GetWhileLoop().GetBody())
		}

		// Invalid body alone (wrong output count, out-of-range slot, or malformed loop header) passes through untouched.
		badCases := []struct {
			name   string
			mutate func(*pb.DefineFunctionRequest)
		}{
			{"body_wrong_output_count", func(r *pb.DefineFunctionRequest) {
				r.Ops[0].WhileLoop.Body.OutputSlots = []uint32{2, 0}
			}},
			{"body_out_of_range_slot", func(r *pb.DefineFunctionRequest) {
				r.Ops[0].WhileLoop.Body.Ops[0].Args[0] = slotArg(9)
			}},
			{"empty_carried_slots", func(r *pb.DefineFunctionRequest) {
				r.Ops[0].WhileLoop.CarriedSlots = nil
			}},
			{"while_loop_with_op_name", func(r *pb.DefineFunctionRequest) {
				r.Ops[0].Op = "aten.neg.default"
			}},
			{"while_loop_unpack_mismatch", func(r *pb.DefineFunctionRequest) {
				r.Ops[0].UnpackOutputs = 2
			}},
		}
		for _, tc := range badCases {
			t.Run(tc.name, func(t *testing.T) {
				bad := &pb.DefineFunctionRequest{
					NumInputs: 2,
					Ops: []*pb.FunctionOp{{
						WhileLoop: &pb.WhileLoopOp{
							Cond:           validCond(),
							Body:           validBody(),
							CarriedSlots:   []uint32{0},
							InvariantSlots: []uint32{1},
						},
					}},
					OutputSlots: []uint32{2},
					SlotMeta:    []*pb.SlotMeta{m, bMeta, m},
				}
				tc.mutate(bad)
				orig := proto.CloneOf(bad)
				if got, n := rewriteDefineFunctionWithRules(bad, rules); n != 0 || got != bad || !proto.Equal(bad, orig) {
					t.Fatalf("%s: rewrites=%d samePtr=%v, want 0 and untouched", tc.name, n, got == bad)
				}
			})
		}
	})
}
