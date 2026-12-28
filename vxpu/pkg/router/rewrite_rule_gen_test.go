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

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func TestGeneratedRuleDescriptors(t *testing.T) {
	if got := GeneratedRuleDescriptors(); len(got) != 10 {
		t.Fatalf("len(GeneratedRuleDescriptors()) = %d, want 10", len(got))
	}
	csa2 := GeneratedRuleDescriptor(csa2AttentionRuleName)
	if csa2 == nil || csa2.CatalogOp != csa2AttentionCatalogOp || csa2.PureOp != csa2AttentionWorkerOp ||
		csa2.Anchor != "Div" || csa2.Bounded || !slices.Equal(csa2.RootOps, []string{"aten.div.Tensor"}) {
		t.Fatalf("unexpected csa2_attention descriptor: %+v", csa2)
	}
	bf16 := GeneratedRuleDescriptor(bf16IndexedMatvecRuleName)
	if bf16 == nil || bf16.CatalogOp != bf16IndexedMatvecCatalogOp || bf16.PureOp != bf16IndexedMatvecWorkerOp ||
		len(bf16.Nodes) != 2 || bf16.Nodes[1].Field != "Squeeze.Squeeze" || !bf16.Nodes[1].Optional || bf16.Nodes[1].Edge != "use:BMM.0" {
		t.Fatalf("unexpected bf16_indexed_matvec descriptor: %+v", bf16)
	}
	fp4Grouped := GeneratedRuleDescriptor(fp4GroupedMMRuleName)
	if fp4Grouped == nil || fp4Grouped.CatalogOp != fp4GroupedMMCatalogOp || fp4Grouped.PureOp != fp4GroupedMMWorkerOp ||
		fp4Grouped.Anchor != "Op" || fp4Grouped.Bounded || !slices.Equal(fp4Grouped.RootOps, []string{"aten._grouped_mm.default"}) ||
		len(fp4Grouped.Nodes) != 2 || fp4Grouped.Nodes[1].Field != "Trans.Trans" || !fp4Grouped.Nodes[1].Optional ||
		fp4Grouped.Nodes[1].Edge != "from:Op.1:mat2" || fp4Grouped.Nodes[1].Peel != "fp_casts" {
		t.Fatalf("unexpected fp4_grouped_mm descriptor: %+v", fp4Grouped)
	}
	fp4 := GeneratedRuleDescriptor(fp4IndexedMatvecRuleName)
	if fp4 == nil || fp4.CatalogOp != fp4IndexedMatvecCatalogOp || fp4.PureOp != fp4IndexedMatvecWorkerOp ||
		len(fp4.Nodes) != 2 || fp4.Nodes[1].Field != "Squeeze.Squeeze" || !fp4.Nodes[1].Optional || fp4.Nodes[1].Edge != "use:BMM.0" {
		t.Fatalf("unexpected fp4_indexed_matvec descriptor: %+v", fp4)
	}
	norm := GeneratedRuleDescriptor(fusedAddRMSNormRuleName)
	if norm == nil {
		t.Fatalf("missing descriptor for %q", fusedAddRMSNormRuleName)
	}
	if norm.CatalogOp != fusedAddRMSNormCatalogOp || norm.PureOp != fusedAddRMSNormWorkerOp || norm.Anchor != "Add" || norm.Bounded {
		t.Fatalf("unexpected fused_add_rmsnorm descriptor header: %+v", norm)
	}
	if !slices.Equal(norm.RootOps, []string{"aten.rms_norm.default"}) {
		t.Fatalf("fused_add_rmsnorm RootOps = %v, want [aten.rms_norm.default]", norm.RootOps)
	}
	if len(norm.Nodes) != 2 || norm.Nodes[1].Field != "Add" || norm.Nodes[1].Edge != "from:Norm.0:input" || norm.Nodes[1].Peel != "aliases" || norm.Nodes[1].Optional {
		t.Fatalf("unexpected fused_add_rmsnorm nodes: %+v", norm.Nodes)
	}

	moe := GeneratedRuleDescriptor(moeTopKSoftmaxRuleName)
	if moe == nil {
		t.Fatalf("missing descriptor for %q", moeTopKSoftmaxRuleName)
	}
	if moe.CatalogOp != moeTopKSoftmaxCatalogOp || moe.PureOp != moeTopKSoftmaxWorkerOp || moe.Anchor != "TopK" || !moe.Bounded {
		t.Fatalf("unexpected moe_topk_softmax descriptor header: %+v", moe)
	}
	if len(moe.Nodes) != 4 || !slices.Equal(moe.Nodes[1].Ops, []string{"aten._softmax.default", "aten.softmax.int"}) {
		t.Fatalf("unexpected moe_topk_softmax nodes: %+v", moe.Nodes)
	}
	if moe.Nodes[1].Edge != "from:TopK.0:self" || moe.Nodes[1].Peel != "aliases" || moe.Nodes[1].Optional {
		t.Fatalf("unexpected moe_topk_softmax softmax edge: %+v", moe.Nodes[1])
	}
	if !moe.Nodes[2].Optional || moe.Nodes[2].Field != "Renorm.Sum" || moe.Nodes[2].Edge != "use:TopK.0" ||
		!moe.Nodes[3].Optional || moe.Nodes[3].Field != "Renorm.Div" || moe.Nodes[3].Edge != "use:TopK.0" {
		t.Fatalf("unexpected moe_topk_softmax optional renorm nodes: %+v", moe.Nodes[2:])
	}

	gqa := GeneratedRuleDescriptor(gqaAttentionRuleName)
	if gqa == nil {
		t.Fatalf("missing descriptor for %q", gqaAttentionRuleName)
	}
	if gqa.CatalogOp != gqaAttentionCatalogOp || gqa.PureOp != gqaAttentionWorkerOp || gqa.Anchor != "SDPA" || gqa.Bounded {
		t.Fatalf("unexpected gqa_attention descriptor header: %+v", gqa)
	}
	if !slices.Equal(gqa.RootOps, []string{"aten.scaled_dot_product_attention.default"}) || len(gqa.Nodes) != 11 {
		t.Fatalf("unexpected gqa_attention root/nodes: %+v", gqa)
	}
	if gqa.Nodes[1].Field != "KRepeat.Flat" || gqa.Nodes[1].Edge != "from:SDPA.1:key" || gqa.Nodes[1].Peel != "identity" || !gqa.Nodes[1].Optional ||
		gqa.Nodes[2].Field != "KRepeat.Expand" || gqa.Nodes[2].Edge != "from:KRepeat.Flat.0:self" || gqa.Nodes[2].Peel != "copies" ||
		gqa.Nodes[4].Field != "VRepeat.Flat" || gqa.Nodes[4].Edge != "from:SDPA.2:value" ||
		gqa.Nodes[5].Field != "VRepeat.Expand" || gqa.Nodes[5].Edge != "from:VRepeat.Flat.0:self" ||
		gqa.Nodes[7].Field != "MaskLE.Cmp" || gqa.Nodes[7].Edge != "from:SDPA.3:attn_mask" || gqa.Nodes[7].Peel != "shapes" ||
		gqa.Nodes[8].Field != "MaskLE.Arange" || gqa.Nodes[8].Edge != "from:MaskLE.Cmp.0:self" ||
		gqa.Nodes[9].Field != "MaskGE.Cmp" || gqa.Nodes[9].Edge != "from:SDPA.3:attn_mask" ||
		gqa.Nodes[10].Field != "MaskGE.Arange" || gqa.Nodes[10].Edge != "from:MaskGE.Cmp.1:other" {
		t.Fatalf("unexpected gqa_attention sub-pattern edges: %+v", gqa.Nodes)
	}

	lin := GeneratedRuleDescriptor(fp8BlockLinearRuleName)
	if lin == nil || lin.CatalogOp != fp8BlockLinearCatalogOp || lin.PureOp != fp8BlockLinearWorkerOp ||
		!slices.Equal(lin.RootOps, []string{"aten.linear.default", "aten.mm.default", "aten.addmm.default"}) {
		t.Fatalf("unexpected fp8_block_linear descriptor: %+v", lin)
	}

	mv := GeneratedRuleDescriptor(fp8BlockIndexedMatvecRuleName)
	if mv == nil || mv.CatalogOp != fp8BlockIndexedMatvecCatalogOp || mv.PureOp != fp8BlockIndexedMatvecWorkerOp ||
		len(mv.Nodes) != 2 || mv.Nodes[1].Field != "Squeeze.Squeeze" || !mv.Nodes[1].Optional || mv.Nodes[1].Edge != "use:BMM.0" {
		t.Fatalf("unexpected fp8_block_indexed_matvec descriptor: %+v", mv)
	}

	gmm := GeneratedRuleDescriptor(fp8BlockGroupedMMRuleName)
	if gmm == nil || gmm.CatalogOp != fp8BlockGroupedMMCatalogOp || gmm.PureOp != fp8BlockGroupedMMWorkerOp ||
		len(gmm.Nodes) != 3 ||
		gmm.Nodes[1].Field != "Trans.Trans" || !gmm.Nodes[1].Optional || gmm.Nodes[1].Edge != "from:Op.1:mat2" || gmm.Nodes[1].Peel != "fp_casts" ||
		gmm.Nodes[2].Field != "DirectDequant.Root" || !gmm.Nodes[2].Optional || gmm.Nodes[2].Edge != "from:Op.1:mat2" || gmm.Nodes[2].Peel != "fp_casts" {
		t.Fatalf("unexpected fp8_block_grouped_mm descriptor: %+v", gmm)
	}
}

func TestMoeWeightRenormHighFanOutShortCircuit(t *testing.T) {
	// Build a graph where TopK raw weights feed 400 consumers (200 sum + 200 div).
	// Without an O(1) useCount guard before the nested use= loops, matching would
	// perform O(U^3) work per call.
	const pairs = 200
	b := newFnGraph("moe_high_fanout", testSlotMeta("float32", 4, 8))
	topkOut := b.addOp(&pb.FunctionOp{
		Op:            "aten.topk.default",
		UnpackOutputs: 2,
		Args:          []*pb.OpArg{slotArg(0), intArg(2)},
	}, testSlotMeta("float32", 4, 2), testSlotMeta("int64", 4, 2))
	last := topkOut
	for range pairs {
		denom := b.addOp(&pb.FunctionOp{
			Op:   "aten.sum.dim_IntList",
			Args: []*pb.OpArg{slotArg(topkOut), seqArg(intArg(-1)), boolArg(true)},
		}, testSlotMeta("float32", 4, 1))
		last = b.addOp(&pb.FunctionOp{
			Op:   "aten.div.Tensor",
			Args: []*pb.OpArg{slotArg(topkOut), slotArg(denom)},
		}, testSlotMeta("float32", 4, 2))
	}
	b.req.OutputSlots = []uint32{last, topkOut + 1}

	g, ok := newSSAGraph(b.req)
	if !ok {
		t.Fatalf("newSSAGraph failed")
	}
	if got := g.useCount(topkOut); got != 2*pairs {
		t.Fatalf("g.useCount(topkOut) = %d, want %d", got, 2*pairs)
	}
	if m, _, ok := matchMoeWeightRenorm(g, topkOut, &g.nodes[0]); ok || m != nil {
		t.Fatalf("matchMoeWeightRenorm unexpectedly matched high-fan-out slot")
	}
	if allocs := testing.AllocsPerRun(50, func() {
		_, _, _ = matchMoeWeightRenorm(g, topkOut, &g.nodes[0])
	}); allocs != 0 {
		t.Fatalf("matchMoeWeightRenorm allocated %.0f times on high-fan-out rejection, want 0", allocs)
	}
}
