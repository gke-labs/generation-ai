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

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// Router graph rewrites use either ssarulegen or plain Go depending on their
// structure.
//
// Define a rewrite with ssarulegen using +ssa:rule and +ssa:pattern struct tags
// when it matches a fixed-arity SSA DAG of named nodes, def-use edges, and
// transparent alias, view, or cast peels. Examples include fused_add_rmsnorm,
// moe_topk_softmax, gqa_attention, and FP8 block matmul rules. The generator
// emits both the zero-reflection structural matcher and the static
// SSARuleDescriptor metadata.
//
// Keep a rewrite in plain Go when it acts as a global or variadic compiler
// pass. Such passes start from a single seed op like aten.mm.default or
// WhileLoopOp and then run unbounded N-way fan-out grouping, arbitrary-depth
// bound-weight or alias reachability, or joint multi-member anchor scheduling.
// Examples include horizontal_mm and while_loop_buffer_donation. Plain Go keeps
// those passes clear without adding one-off variadic machinery to ssarulegen.

//go:generate go run ./internal/ssarulegen -out zz_generated_rewrite_rules.go .

// SSARuleDescriptor describes the static graph structure of a generated SSA
// rewrite rule so planner passes can inspect rule ops and edges as data.
type SSARuleDescriptor struct {
	// Name is the unique rewrite rule identifier.
	Name string
	// CatalogOp names the kernel catalog op required on the target device, or empty.
	CatalogOp string
	// PureOp is the pure worker op emitted by this rule, or empty.
	PureOp string
	// Anchor names the node field where replacement ops are inserted.
	Anchor string
	// Bounded reports whether matching enforces a catalog max_rows limit.
	Bounded bool
	// RootOps lists the ATen op names that trigger this rule.
	RootOps []string
	// Nodes lists the rule's matched nodes, including optional sub-pattern nodes.
	Nodes []SSANodeDescriptor
}

// SSANodeDescriptor describes one matched SSA node in a rewrite rule pattern.
type SSANodeDescriptor struct {
	// Field is the Go struct field name holding this node.
	Field string
	// Ops lists the allowed ATen op names for this node.
	Ops []string
	// Edge describes how this node connects to the pattern.
	Edge string
	// Peel records the transparent peeling mode on the incoming edge, if any.
	Peel string
	// Optional reports whether this node belongs to an optional sub-pattern.
	Optional bool
}

// GeneratedRuleDescriptors returns a copy of all generated rule descriptors.
func GeneratedRuleDescriptors() []SSARuleDescriptor { return slices.Clone(generatedRuleDescriptors) }

// GeneratedRuleDescriptor returns the generated descriptor for name, or nil.
func GeneratedRuleDescriptor(name string) *SSARuleDescriptor {
	for i := range generatedRuleDescriptors {
		if generatedRuleDescriptors[i].Name == name {
			d := generatedRuleDescriptors[i]
			return &d
		}
	}
	return nil
}

func opSlot(op *pb.FunctionOp, pos int, name string) (uint32, bool) {
	if pos < len(op.GetArgs()) {
		return argSlot(op.GetArgs()[pos])
	}
	for _, kw := range op.GetKwargs() {
		if kw.GetName() == name {
			return argSlot(kw.GetValue())
		}
	}
	return 0, false
}

func slotPrivate(g *ssaGraph, slot uint32) bool {
	return !g.isGraphOutput(slot) && g.useCount(slot) == 1
}

func shapeLeadingMatch(got, ref []int64, last int64) bool {
	return len(ref) > 0 && len(got) == len(ref) &&
		slices.Equal(got[:len(ref)-1], ref[:len(ref)-1]) && got[len(got)-1] == last
}

func argIntEq(a *pb.OpArg, want int64) bool { i, ok := argInt(a); return ok && i == want }

func isKind[T any](a *pb.OpArg) bool { _, ok := a.GetKind().(T); return a != nil && ok }

func bindOpArgs(op *pb.FunctionOp, names ...string) ([]*pb.OpArg, bool) {
	if op == nil {
		return nil, false
	}
	return bindOp(op, op.GetOp(), 0, names...)
}

func validSlotMeta(m *pb.SlotMeta, rank int) bool {
	return m != nil && m.GetDtype() != "" && len(m.GetShape()) == rank &&
		!slices.ContainsFunc(m.GetShape(), func(d int64) bool { return d < 0 })
}

func validSlotMetaMin(m *pb.SlotMeta, minRank int) bool {
	return m != nil && m.GetDtype() != "" && len(m.GetShape()) >= minRank &&
		!slices.ContainsFunc(m.GetShape(), func(d int64) bool { return d < 0 })
}
