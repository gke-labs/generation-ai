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
	"slices"
	"testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func buildPatternTestGraph(t *testing.T, numInputs uint32, ops []*pb.FunctionOp, meta []*pb.SlotMeta) *ssaGraph {
	t.Helper()
	g, ok := newSSAGraph(&pb.DefineFunctionRequest{
		NumInputs:   numInputs,
		Ops:         ops,
		OutputSlots: []uint32{uint32(len(meta) - 1)},
		SlotMeta:    meta,
	})
	if !ok {
		t.Fatalf("newSSAGraph failed")
	}
	return g
}

func TestPatternEngine_BacktrackingAndSlotEquality(t *testing.T) {
	m := testSlotMeta("bfloat16", 2, 4)
	// Graph:
	//   2 = relu(0)
	//   3 = relu(1)
	//   4 = mul(2, 3)         <- both operands are relu!
	//   5 = neg(1)            <- shares slot 1 with relu(1), NOT relu(0)
	//   6 = add(5, 4)         <- operands reversed relative to pattern
	g := buildPatternTestGraph(t, 2, []*pb.FunctionOp{
		{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}},
		{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(1)}},
		{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(2), slotArg(3)}},
		{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(1)}},
		{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(5), slotArg(4)}},
	}, []*pb.SlotMeta{m, m, m, m, m, m, m})

	pat := patOp("aten.add.Tensor",
		patOp("aten.mul.Tensor",
			patOp("aten.relu.default", patSlot("x")).as("relu"),
			patSlot("other"),
		).commute().as("mul"),
		patOp("aten.neg.default", patSlot("x")).as("neg"),
	).commute().as("add")

	// Verify the pattern tree is directly inspectable as data.
	if pat.kind != patKindOp || pat.opName != "aten.add.Tensor" || !pat.commutative || len(pat.args) != 2 {
		t.Fatalf("unexpected pattern metadata: %+v", pat)
	}

	env, ok := matchPattern(g, &g.nodes[4], &pat, nil)
	if !ok {
		t.Fatalf("expected commutative backtracking match to succeed")
	}
	if env.slot("x") != 1 || env.slot("other") != 2 || env.node("relu") != &g.nodes[1] {
		t.Fatalf("got x=%d other=%d relu=%d, want x=1 other=2 relu=node[1]",
			env.slot("x"), env.slot("other"), env.node("relu").idx)
	}
	// Failed branch visited node[0] (relu(0)); rollback must exclude it from env.matched.
	if slices.Contains(env.matched, &g.nodes[0]) {
		t.Fatalf("stale node[0] leaked into matched after backtracking: %v", env.matched)
	}
	for _, wantIdx := range []int{4, 2, 1, 3} {
		if !slices.Contains(env.matched, &g.nodes[wantIdx]) {
			t.Fatalf("missing node[%d] in matched", wantIdx)
		}
	}

	// Mismatched slot equality fails cleanly.
	mismatch := buildPatternTestGraph(t, 2, []*pb.FunctionOp{
		{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}},
		{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(1)}},
		{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(2), slotArg(3)}},
	}, []*pb.SlotMeta{m, m, m, m, m})
	sameInPat := patOp("aten.add.Tensor",
		patOp("aten.relu.default", patSlot("x")),
		patOp("aten.neg.default", patSlot("x")),
	)
	if _, ok := matchPattern(mismatch, &mismatch.nodes[2], &sameInPat, nil); ok {
		t.Fatalf("expected reused capture name with distinct slots to fail")
	}
}

func TestPatternEngine_PeelBarrierAndAlternation(t *testing.T) {
	mBF := testSlotMeta("bfloat16", 2, 4)
	mF16 := testSlotMeta("float16", 2, 4)
	mF32 := testSlotMeta("float32", 2, 4)

	t.Run("peel_collects_nodes", func(t *testing.T) {
		// 0 (bf16) -> 1 (cast fp16) -> 2 (cast fp32) -> 3 (alias) -> 4 (relu)
		g := buildPatternTestGraph(t, 1, []*pb.FunctionOp{
			{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(0), {Kind: &pb.OpArg_DtypeVal{DtypeVal: "float16"}}}},
			{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(1), {Kind: &pb.OpArg_DtypeVal{DtypeVal: "float32"}}}},
			{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(2)}},
			{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(3)}},
		}, []*pb.SlotMeta{mBF, mF16, mF32, mF32, mF32})

		anyCasts := patOp("aten.relu.default", patAlias(patPeel(peelCasts, patSlot("src"))))
		env, ok := matchPattern(g, &g.nodes[3], &anyCasts, nil)
		if !ok || env.slot("src") != 0 || len(env.matched) != 4 {
			t.Fatalf("anyCasts ok=%v src=%d matched=%d, want ok=true src=0 matched=4", ok, env.slot("src"), len(env.matched))
		}
	})

	t.Run("rejects_traversal_across_mutation_barrier", func(t *testing.T) {
		// 1 = neg(0); 2 = add_(0, 0) [barrier]; 3 = relu(1)
		g := buildPatternTestGraph(t, 1, []*pb.FunctionOp{
			{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(0)}},
			{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(0)}},
			{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(1)}},
		}, []*pb.SlotMeta{mBF, mBF, mBF, mBF})
		pat := patOp("aten.relu.default", patOp("aten.neg.default", patSlot("x")))
		if _, ok := matchPattern(g, &g.nodes[2], &pat, nil); ok {
			t.Fatalf("expected pattern match across mutation barrier to be rejected")
		}
	})

	t.Run("alternation_rollback_and_nested_captures", func(t *testing.T) {
		// 1 = to.dtype(0, fp32); 2 = relu(1)
		g := buildPatternTestGraph(t, 1, []*pb.FunctionOp{
			{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(0), {Kind: &pb.OpArg_DtypeVal{DtypeVal: "float32"}}}},
			{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(1)}},
		}, []*pb.SlotMeta{mBF, mF32, mF32})

		// Optional cast wrapper expressed via patAny rolls back cast when check rejects it.
		optWrap := patOp("aten.relu.default", patAny(patPureCast(patSlot("in")).as("cast"), patSlot("in")))
		env1, ok := matchPattern(g, &g.nodes[1], &optWrap, nil)
		if !ok || env1.slot("in") != 0 || env1.node("cast") != &g.nodes[0] || len(env1.matched) != 2 {
			t.Fatalf("opt accept: ok=%v in=%d cast=%v matched=%d", ok, env1.slot("in"), env1.node("cast"), len(env1.matched))
		}
		env2, ok := matchPattern(g, &g.nodes[1], &optWrap, func(e *patEnv) bool {
			return g.meta(e.slot("in")).GetDtype() == "float32"
		})
		if !ok || env2.slot("in") != 1 || env2.node("cast") != nil || len(env2.matched) != 1 {
			t.Fatalf("opt fallback: ok=%v in=%d cast=%v matched=%d", ok, env2.slot("in"), env2.node("cast"), len(env2.matched))
		}

		// Nested patAny of ops captures both node and slot on the outer patAny.
		nestedAny := patOp("aten.relu.default",
			patAny(
				patAny(patOp("aten.neg.default", patSlot("src")), patPureCast(patSlot("src"))),
				patOp("aten.silu.default", patSlot("src")),
			).as("inner"),
		)
		env3, ok := matchPattern(g, &g.nodes[1], &nestedAny, nil)
		if !ok || env3.node("inner") != &g.nodes[0] || env3.slot("inner") != 1 {
			t.Fatalf("nested patAny: ok=%v node=%v slot=%d", ok, env3.node("inner"), env3.slot("inner"))
		}

		// Scalar patAny binds capture on the outer patAny.
		scalarG := buildPatternTestGraph(t, 1, []*pb.FunctionOp{
			{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(1)}},
		}, []*pb.SlotMeta{mBF, mBF})
		scalarAny := patOp("aten.slice.Tensor", patSlot("s"), patAny(patBool(""), patInt("")).as("dim"))
		env4, ok := matchPattern(scalarG, &scalarG.nodes[0], &scalarAny, nil)
		if !ok {
			t.Fatalf("scalar patAny failed")
		}
		if v, okV := env4.intVal("dim"); !okV || v != 1 {
			t.Fatalf("scalar patAny dim=(%d, %v), want (1, true)", v, okV)
		}
	})
}

func TestPatternEngine_KwargsAttrsAndShapeDtypeUnification(t *testing.T) {
	m3 := testSlotMeta("bfloat16", 2, 3, 8)
	m3K := testSlotMeta("bfloat16", 2, 3, 4)
	m1 := testSlotMeta("bfloat16", 8)
	mBadDt := testSlotMeta("float32", 2, 3, 8)
	mBadSh := testSlotMeta("bfloat16", 2, 5, 8)

	t.Run("optional_kwargs_params_rejection_and_scalar_validation", func(t *testing.T) {
		addPat := patOp("aten.add.Tensor", patSlot("a"), patSlot("b")).withOptionalKwarg("alpha", patNumEq(1))
		for _, tc := range []struct {
			name   string
			kwargs []*pb.NamedOpArg
			wantOK bool
		}{
			{"omitted", nil, true},
			{"alpha_int_1", []*pb.NamedOpArg{{Name: "alpha", Value: intArg(1)}}, true},
			{"alpha_float_1", []*pb.NamedOpArg{{Name: "alpha", Value: fltArg(1.0)}}, true},
			{"alpha_2", []*pb.NamedOpArg{{Name: "alpha", Value: intArg(2)}}, false},
			{"alpha_none", []*pb.NamedOpArg{{Name: "alpha", Value: &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}}}, false},
			{"unknown_kwarg", []*pb.NamedOpArg{{Name: "extra", Value: intArg(1)}}, false},
		} {
			g := buildPatternTestGraph(t, 2, []*pb.FunctionOp{
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}, Kwargs: tc.kwargs},
			}, []*pb.SlotMeta{m3, m3, m3})
			if _, ok := matchPattern(g, &g.nodes[0], &addPat, nil); ok != tc.wantOK {
				t.Fatalf("%s: got ok=%v, want %v", tc.name, ok, tc.wantOK)
			}
		}

		// Combining params with withOptionalKwarg must fail explicitly rather than ignoring kwargs.
		badCombo := patOpNamed("aten.add.Tensor", []string{"self", "other"}, patSlot("a"), patSlot("b")).
			withOptionalKwarg("alpha", patNumEq(1))
		gAdd := buildPatternTestGraph(t, 2, []*pb.FunctionOp{
			{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
		}, []*pb.SlotMeta{m3, m3, m3})
		if _, ok := matchPattern(gAdd, &gAdd.nodes[0], &badCombo, nil); ok {
			t.Fatalf("expected params + kwargs combination to be rejected")
		}

		// Reusing a capture name on optional scalar args must enforce equality across omitted/present.
		noneArg := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
		sameOptPat := patOpNamed("aten.slice.Tensor", []string{"self", "dim", "start", "end", "step"},
			patSlot("s"), patInt("d"), patInt("bound").orNone(), patInt("bound").orNone(), patInt("step").orOmitted(),
		)
		for _, tc := range []struct {
			name   string
			start  *pb.OpArg
			end    *pb.OpArg
			wantOK bool
		}{
			{"both_none", noneArg, noneArg, true},
			{"same_int", intArg(4), intArg(4), true},
			{"present_then_none", intArg(4), noneArg, false},
			{"none_then_present", noneArg, intArg(4), false},
		} {
			g := buildPatternTestGraph(t, 1, []*pb.FunctionOp{
				{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(-1), tc.start, tc.end}},
			}, []*pb.SlotMeta{m3, m3})
			if _, ok := matchPattern(g, &g.nodes[0], &sameOptPat, nil); ok != tc.wantOK {
				t.Fatalf("reused optional capture %s: got ok=%v, want %v", tc.name, ok, tc.wantOK)
			}
		}

		for _, tc := range []struct {
			name   string
			arg    *pb.OpArg
			wantOK bool
		}{
			{"zero", fltArg(0), true},
			{"int_exact", intArg(1 << 53), true},
			{"int_neg_exact", intArg(-(1 << 53)), true},
			{"int_too_large", intArg((1 << 53) + 1), false},
			{"nan", fltArg(math.NaN()), false},
			{"inf", fltArg(math.Inf(1)), false},
		} {
			if _, ok := argNum(tc.arg); ok != tc.wantOK {
				t.Fatalf("argNum(%s) = %v, want %v", tc.name, ok, tc.wantOK)
			}
		}
	})

	t.Run("shape_and_dtype_unification", func(t *testing.T) {
		g := buildPatternTestGraph(t, 5, []*pb.FunctionOp{
			{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(0)}},
		}, []*pb.SlotMeta{m3, m3K, m1, mBadDt, mBadSh, m3})

		var e patEnv
		if !e.unifyDtype(g, "dt", fusedAddRMSNormDtypes, 0, 1, 2) || e.dtype("dt") != "bfloat16" {
			t.Fatalf("expected shared bfloat16 dtype")
		}
		if e.unifyDtype(g, "dt", fusedAddRMSNormDtypes, 3) {
			t.Fatalf("expected mismatched float32 dtype to fail unification")
		}
		if !e.unifyShapeSuffix(g, "lead", []string{"D"}, 0) ||
			!e.unifyShapeSuffix(g, "lead", []string{"K"}, 1) ||
			!e.unifyShape(g, []string{"D"}, 2) {
			t.Fatalf("expected prefix and suffix unification to succeed")
		}
		if e.dim("D") != 8 || e.dim("K") != 4 || !slices.Equal(e.shape("lead"), []int64{2, 3}) {
			t.Fatalf("unexpected bound dims: D=%d K=%d lead=%v", e.dim("D"), e.dim("K"), e.shape("lead"))
		}
		if e.unifyShapeSuffix(g, "lead", []string{"D"}, 4) {
			t.Fatalf("expected mismatched leading shape [2, 5] vs [2, 3] to fail")
		}
	})
}
