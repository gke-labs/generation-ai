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
	if got := GeneratedRuleDescriptors(); len(got) != 2 {
		t.Fatalf("len(GeneratedRuleDescriptors()) = %d, want 2", len(got))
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
	if !moe.Nodes[2].Optional || moe.Nodes[2].Edge != "use:TopK.0" || !moe.Nodes[3].Optional || moe.Nodes[3].Edge != "use:TopK.0" {
		t.Fatalf("unexpected moe_topk_softmax optional renorm nodes: %+v", moe.Nodes[2:])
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
