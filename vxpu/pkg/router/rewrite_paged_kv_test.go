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

func assertPagedOp(t *testing.T, op *pb.FunctionOp, wantOp string, wantSlots ...uint32) {
	t.Helper()
	if op.GetOp() != wantOp || len(op.GetKwargs()) != 0 {
		t.Fatalf("op=%q kwargs=%v, want %q with no kwargs", op.GetOp(), op.GetKwargs(), wantOp)
	}
	for i, want := range wantSlots {
		if got, ok := argSlot(op.GetArgs()[i]); !ok || got != want {
			t.Fatalf("%s arg[%d] = (%d, %v), want (%d, true)", wantOp, i, got, ok, want)
		}
	}
}

func TestRewritePagedKV(t *testing.T) {
	single := parseATenGraph(t, `%q: bf16[2, 8, 1, 64]
%k: bf16[2, 2, 1, 64]
%v: bf16[2, 2, 1, 64]
%kc: bf16[2, 2, 64, 64]
%vc: bf16[2, 2, 64, 64]
%pos: i64[1]
bound %w: bf16[2, 8, 1, 64]
%kc1: bf16[2, 2, 64, 64] = aten.index_copy.default(%kc, 2, %pos, %k)
%vc1: bf16[2, 2, 64, 64] = aten.index_copy.default(%vc, 2, %pos, %v)
%a: bf16[2, 8, 1, 64] = vxpu.gqa_attention.default(%q, %kc1, %vc1, %pos, 0.125)
%p: bf16[2, 8, 1, 64] = aten.add.Tensor(%a, %w)
return %p`)
	orig := proto.CloneOf(single)
	got, plan, n := rewritePagedKV(single, 16)
	if _, ok := newSSAGraph(got); !ok || n != 1 || plan == nil || !proto.Equal(single, orig) || got.GetNumInputs() != 7 ||
		!metaMatches(got.GetSlotMeta()[3], []int64{8, 2, 16, 64}, "bfloat16") ||
		!metaMatches(got.GetSlotMeta()[4], []int64{8, 2, 16, 64}, "bfloat16") ||
		!metaMatches(got.GetSlotMeta()[6], []int64{2, 4}, "int32") {
		t.Fatalf("single: n=%d plan=%v mutated=%v NumInputs=%d metas=%v", n, plan, !proto.Equal(single, orig), got.GetNumInputs(), got.GetSlotMeta())
	}
	assertPagedOp(t, got.GetOps()[0], pagedKVWriteWorkerOp, 1, 2, 3, 4, 6, 5)
	assertPagedOp(t, got.GetOps()[1], pagedGQAAttentionWorkerOp, 0, 3, 4, 6, 5)
	if wSlot, ok := argSlot(got.GetOps()[2].GetArgs()[1]); !ok || wSlot != 7 || !slices.Equal(got.GetOutputSlots(), []uint32{10}) {
		t.Fatalf("single weight=%d outputs=%v", wSlot, got.GetOutputSlots())
	}

	multi := parseATenGraph(t, `%q0: bf16[1, 8, 2, 64]
%k0: bf16[1, 2, 2, 64]
%v0: bf16[1, 2, 2, 64]
%kc0: bf16[1, 2, 50, 64]
%vc0: bf16[1, 2, 50, 64]
%k1: bf16[1, 4, 2, 64]
%v1: bf16[1, 4, 2, 64]
%kc1: bf16[1, 4, 50, 64]
%vc1: bf16[1, 4, 50, 64]
%pos: i32[2]
_: bf16[1, 2, 50, 64] = aten.index_copy_.default(%kc0, 2, %pos, %k0)
_: bf16[1, 2, 50, 64] = aten.index_copy_.default(%vc0, 2, %pos, %v0)
%a0: bf16[1, 8, 2, 64] = vxpu.gqa_attention.default(%q0, %kc0, %vc0, %pos, 0.125)
%ku: bf16[1, 4, 50, 64] = aten.index_put_.default(%kc1, [none, none, %pos], %k1)
%vu: bf16[1, 4, 50, 64] = aten.index_put_.default(%vc1, [none, none, %pos, none], %v1, false)
%a1: bf16[1, 8, 2, 64] = vxpu.gqa_attention.default(%a0, %ku, %vu, %pos, 0.125)
return %a1`)
	gotM, _, nM := rewritePagedKV(multi, 16)
	if _, ok := newSSAGraph(gotM); !ok || nM != 2 || gotM.GetNumInputs() != 11 ||
		!metaMatches(gotM.GetSlotMeta()[3], []int64{4, 2, 16, 64}, "bfloat16") ||
		!metaMatches(gotM.GetSlotMeta()[7], []int64{4, 4, 16, 64}, "bfloat16") ||
		!metaMatches(gotM.GetSlotMeta()[10], []int64{1, 4}, "int32") {
		t.Fatalf("multi: n=%d NumInputs=%d metas=%v", nM, gotM.GetNumInputs(), gotM.GetSlotMeta())
	}
	assertPagedOp(t, gotM.GetOps()[0], pagedKVWriteWorkerOp, 1, 2, 3, 4, 10, 9)
	assertPagedOp(t, gotM.GetOps()[1], pagedGQAAttentionWorkerOp, 0, 3, 4, 10, 9)
	assertPagedOp(t, gotM.GetOps()[2], pagedKVWriteWorkerOp, 5, 6, 7, 8, 10, 9)
	assertPagedOp(t, gotM.GetOps()[3], pagedGQAAttentionWorkerOp, 12, 7, 8, 10, 9)
}

func TestRewritePagedKV_FailClosedAndDefaultPath(t *testing.T) {
	const (
		hdr = `%q: bf16[1, 4, 1, 32]
%k: bf16[1, 2, 1, 32]
%v: bf16[1, 2, 1, 32]
%kc: bf16[1, 2, 32, 32]
%vc: bf16[1, 2, 32, 32]
%pos: i64[1]
`
		kv = `%kc1: bf16[1, 2, 32, 32] = aten.index_copy.default(%kc, 2, %pos, %k)
%vc1: bf16[1, 2, 32, 32] = aten.index_copy.default(%vc, 2, %pos, %v)
`
		gqa = `%out: bf16[1, 4, 1, 32] = vxpu.gqa_attention.default(%q, %kc1, %vc1, %pos, 0.125)
`
	)
	for name, body := range map[string]string{
		"aliased":       "%a: bf16[2, 32, 32] = aten.view.default(%kc, [2, 32, 32])\n" + kv + gqa + "return %out, %a",
		"wrong_axis":    "%kc1: bf16[1, 2, 32, 32] = aten.index_copy.default(%kc, 1, %pos, %k)\n%vc1: bf16[1, 2, 32, 32] = aten.index_copy.default(%vc, 2, %pos, %v)\n" + gqa + "return %out",
		"shared_kv":     "%kc1: bf16[1, 2, 32, 32] = aten.index_copy.default(%kc, 2, %pos, %k)\n%out: bf16[1, 4, 1, 32] = vxpu.gqa_attention.default(%q, %kc1, %kc1, %pos, 0.125)\nreturn %out",
		"accumulate":    "%kc1: bf16[1, 2, 32, 32] = aten.index_put.default(%kc, [none, none, %pos], %k, true)\n%vc1: bf16[1, 2, 32, 32] = aten.index_put.default(%vc, [none, none, %pos], %v, false)\n" + gqa + "return %out",
		"sdpa":          kv + "%out: bf16[1, 4, 1, 32] = aten.scaled_dot_product_attention.default(%q, %kc1, %vc1, none, 0.0, false, 0.125, true)\nreturn %out",
		"returned_kv":   kv + gqa + "return %out, %kc1, %vc1",
		"returned_inpl": "_: bf16[1, 2, 32, 32] = aten.index_copy_.default(%kc, 2, %pos, %k)\n_: bf16[1, 2, 32, 32] = aten.index_copy_.default(%vc, 2, %pos, %v)\n%out: bf16[1, 4, 1, 32] = vxpu.gqa_attention.default(%q, %kc, %vc, %pos, 0.125)\nreturn %out, %kc",
	} {
		if req := parseATenGraph(t, hdr+body); func() bool { g, _, n := rewritePagedKV(req, 16); return n != 0 || g != req }() {
			t.Fatalf("%s: expected fail-closed", name)
		}
	}
	base := parseATenGraph(t, hdr+kv+gqa+"return %out")
	dyn := proto.CloneOf(base)
	dyn.SlotMeta[3] = &pb.SlotMeta{}
	if g, _, n := rewritePagedKV(dyn, 16); n != 0 || g != dyn {
		t.Fatalf("dynamic S_max: got n=%d", n)
	}
	huge := proto.CloneOf(base)
	for _, slot := range []int{3, 4, 6, 7} {
		huge.SlotMeta[slot].Shape[2] = pagedKVMaxTotalBlocks*16 + 16
	}
	if g, _, n := rewritePagedKV(huge, 16); n != 0 || g != huge {
		t.Fatalf("oversized block count: got n=%d", n)
	}
	if g, _, n := rewritePagedKV(base, 0); n != 0 || g != base {
		t.Fatalf("pageSize=0: got n=%d", n)
	}
	if gotDef, summary := rewriteDefineFunctionForDevice(base, "cuda:0"); len(summary) != 0 || !proto.Equal(gotDef, base) {
		t.Fatalf("default device rewrite changed contiguous graph: summary=%v", summary)
	}
	if _, sum, plan := rewriteDefineFunctionWithPagedKV(base, "cuda:0", nil, 16); len(sum) != 1 || sum[0].GetRule() != pagedKVRuleName || sum[0].GetAppliedCount() != 1 || plan == nil {
		t.Fatalf("opt-in paged KV summary = %v, plan = %v", sum, plan)
	}
}
