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
	"maps"
	"math"
	"slices"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	maxFusionArgDepth = 32
	maxRewritePasses  = 8
	maxSubgraphDepth  = 16
	// maxBoundAliasSlots bounds total op outputs and watched-slot map entries
	// scanned across a request and nested WhileLoopOp subgraphs so malformed
	// UnpackOutputs cannot exhaust router memory.
	maxBoundAliasSlots = 1 << 18
)

type ssaPeelMode uint8

const (
	// peelAliases peels pure shape-preserving alias ops (alias, detach, and same-shape view/reshape/_unsafe_view).
	peelAliases ssaPeelMode = 1 << iota
	// peelViews peels pure view, alias, reshape, and contiguous ops.
	peelViews
	// peelCasts peels pure same-device dtype cast ops with matching non-negative shapes.
	peelCasts
	// peelFPCast peels pure same-device floating-point cast ops (bfloat16, float16, float32) with matching non-negative shapes.
	peelFPCast
	// peelFullSlice peels pure full-range same-shape aten.slice.Tensor ops.
	peelFullSlice
	// peelSameCopies peels pure same-shape aten.contiguous.default and aten.clone.default ops.
	peelSameCopies
	// peelShapeOps peels pure shape-changing view, reshape, _unsafe_view, unsqueeze, and expand ops.
	peelShapeOps
	// peelCrossBarrier permits stripTransparent to cross mutation barriers while still requiring pure nodes.
	peelCrossBarrier

	// peelIdentity peels same-shape aliases and full-range slices.
	peelIdentity = peelAliases | peelFullSlice
	// peelCopies adds same-shape contiguous and clone ops to peelIdentity.
	peelCopies = peelIdentity | peelSameCopies
	// peelFPCasts adds same-shape floating-point casts to peelCopies.
	peelFPCasts = peelCopies | peelFPCast
	// peelShapes peels identity, copy, shape-changing, and pure cast ops.
	peelShapes = peelCopies | peelShapeOps | peelCasts
)

var (
	// pureOps allowlists pure, deterministic, non-mutating ops. Unlisted ops and
	// ops carrying an "out" kwarg act as mutation barriers. Self-registered rewrite
	// rules add the pure ops they produce through ssaRewriteRule.pureOps.
	pureOps = map[string]bool{
		"aten.__rshift__.Scalar":                    true,
		"aten._grouped_mm.default":                  true,
		"aten._reshape_alias.default":               true,
		"aten._softmax.default":                     true,
		"aten._to_copy.default":                     true,
		"aten._unsafe_view.default":                 true,
		"aten.abs.default":                          true,
		"aten.add.Scalar":                           true,
		"aten.add.Tensor":                           true,
		"aten.addmm.default":                        true,
		"aten.alias.default":                        true,
		"aten.all.default":                          true,
		"aten.all.dim":                              true,
		"aten.amax.default":                         true,
		"aten.amin.default":                         true,
		"aten.any.default":                          true,
		"aten.any.dim":                              true,
		"aten.arange.default":                       true,
		"aten.arange.start":                         true,
		"aten.arange.start_step":                    true,
		"aten.argmax.default":                       true,
		"aten.argmin.default":                       true,
		"aten.as_strided.default":                   true,
		"aten.bitwise_and.Scalar":                   true,
		"aten.bitwise_and.Tensor":                   true,
		"aten.bitwise_left_shift.Scalar":            true,
		"aten.bitwise_left_shift.Tensor":            true,
		"aten.bitwise_not.default":                  true,
		"aten.bitwise_or.Scalar":                    true,
		"aten.bitwise_or.Tensor":                    true,
		"aten.bitwise_right_shift.Scalar":           true,
		"aten.bitwise_right_shift.Tensor":           true,
		"aten.bitwise_xor.Scalar":                   true,
		"aten.bitwise_xor.Tensor":                   true,
		"aten.bmm.default":                          true,
		"aten.cat.default":                          true,
		"aten.chunk.default":                        true,
		"aten.clamp.default":                        true,
		"aten.clamp_max.default":                    true,
		"aten.clamp_min.default":                    true,
		"aten.clone.default":                        true,
		"aten.constant_pad_nd.default":              true,
		"aten.contiguous.default":                   true,
		"aten.convolution.default":                  true,
		"aten.copysign.Scalar":                      true,
		"aten.copysign.Tensor":                      true,
		"aten.cos.default":                          true,
		"aten.cummax.default":                       true,
		"aten.cumsum.default":                       true,
		"aten.detach.default":                       true,
		"aten.diagonal.default":                     true,
		"aten.div.Scalar":                           true,
		"aten.div.Scalar_mode":                      true,
		"aten.div.Tensor":                           true,
		"aten.div.Tensor_mode":                      true,
		"aten.einsum.default":                       true,
		"aten.embedding.default":                    true,
		"aten.eq.Scalar":                            true,
		"aten.eq.Tensor":                            true,
		"aten.exp.default":                          true,
		"aten.expand.default":                       true,
		"aten.expand_as.default":                    true,
		"aten.fill.Scalar":                          true,
		"aten.flatten.using_ints":                   true,
		"aten.floor_divide.Scalar":                  true,
		"aten.floor_divide.default":                 true,
		"aten.full.default":                         true,
		"aten.full_like.default":                    true,
		"aten.gather.default":                       true,
		"aten.ge.Scalar":                            true,
		"aten.ge.Tensor":                            true,
		"aten.gelu.default":                         true,
		"aten.gt.Scalar":                            true,
		"aten.gt.Tensor":                            true,
		"aten.index.Tensor":                         true,
		"aten.index_add.default":                    true,
		"aten.index_copy.default":                   true,
		"aten.index_put.default":                    true,
		"aten.index_select.default":                 true,
		"aten.layer_norm.default":                   true,
		"aten.le.Scalar":                            true,
		"aten.le.Tensor":                            true,
		"aten.lift_fresh_copy.default":              true,
		"aten.linalg_solve_triangular.default":      true,
		"aten.linear.default":                       true,
		"aten.log.default":                          true,
		"aten.logical_and.default":                  true,
		"aten.logical_not.default":                  true,
		"aten.logical_or.default":                   true,
		"aten.lt.Scalar":                            true,
		"aten.lt.Tensor":                            true,
		"aten.masked_fill.Scalar":                   true,
		"aten.masked_fill.Tensor":                   true,
		"aten.matmul.default":                       true,
		"aten.max.default":                          true,
		"aten.max.dim":                              true,
		"aten.maximum.default":                      true,
		"aten.mean.default":                         true,
		"aten.mean.dim":                             true,
		"aten.min.default":                          true,
		"aten.min.dim":                              true,
		"aten.mm.default":                           true,
		"aten.movedim.int":                          true,
		"aten.mul.Scalar":                           true,
		"aten.mul.Tensor":                           true,
		"aten.narrow.default":                       true,
		"aten.ne.Scalar":                            true,
		"aten.ne.Tensor":                            true,
		"aten.neg.default":                          true,
		"aten.new_full.default":                     true,
		"aten.new_ones.default":                     true,
		"aten.new_tensor.default":                   true,
		"aten.new_zeros.default":                    true,
		"aten.ones.default":                         true,
		"aten.ones_like.default":                    true,
		"aten.permute.default":                      true,
		"aten.pow.Tensor_Scalar":                    true,
		"aten.pow.Tensor_Tensor":                    true,
		"aten.prod.default":                         true,
		"aten.prod.dim_int":                         true,
		"aten.reciprocal.default":                   true,
		"aten.relu.default":                         true,
		"aten.remainder.Scalar":                     true,
		"aten.remainder.Tensor":                     true,
		"aten.repeat.default":                       true,
		"aten.repeat_interleave.self_int":           true,
		"aten.reshape.default":                      true,
		"aten.rms_norm.default":                     true,
		"aten.rsqrt.default":                        true,
		"aten.rsub.Scalar":                          true,
		"aten.rsub.Tensor":                          true,
		"aten.scalar_tensor.default":                true,
		"aten.scaled_dot_product_attention.default": true,
		"aten.scatter.src":                          true,
		"aten.scatter.value":                        true,
		"aten.select.int":                           true,
		"aten.select_scatter.default":               true,
		"aten.sigmoid.default":                      true,
		"aten.sign.default":                         true,
		"aten.silu.default":                         true,
		"aten.sin.default":                          true,
		"aten.slice.Tensor":                         true,
		"aten.slice_scatter.default":                true,
		"aten.softmax.int":                          true,
		"aten.softplus.default":                     true,
		"aten.split.Tensor":                         true,
		"aten.split_with_sizes.default":             true,
		"aten.sqrt.default":                         true,
		"aten.square.default":                       true,
		"aten.squeeze.default":                      true,
		"aten.squeeze.dim":                          true,
		"aten.squeeze.dims":                         true,
		"aten.stack.default":                        true,
		"aten.sub.Scalar":                           true,
		"aten.sub.Tensor":                           true,
		"aten.sum.default":                          true,
		"aten.sum.dim_IntList":                      true,
		"aten.t.default":                            true,
		"aten.tanh.default":                         true,
		"aten.tensor.default":                       true,
		"aten.to.dtype":                             true,
		"aten.to.dtype_layout":                      true,
		"aten.topk.default":                         true,
		"aten.transpose.int":                        true,
		"aten.tril.default":                         true,
		"aten.triu.default":                         true,
		"aten.unbind.int":                           true,
		"aten.unflatten.int":                        true,
		"aten.unsqueeze.default":                    true,
		"aten.view.default":                         true,
		"aten.view.dtype":                           true,
		"aten.view_as.default":                      true,
		"aten.where.self":                           true,
		"aten.zeros.default":                        true,
		"aten.zeros_like.default":                   true,
	}

	// alwaysAliasOps lists pure ops that always share storage with arg 0 and never copy.
	alwaysAliasOps = map[string]bool{
		"aten._reshape_alias.default":   true,
		"aten.alias.default":            true,
		"aten.as_strided.default":       true,
		"aten.chunk.default":            true,
		"aten.detach.default":           true,
		"aten.diagonal.default":         true,
		"aten.expand.default":           true,
		"aten.expand_as.default":        true,
		"aten.movedim.int":              true,
		"aten.narrow.default":           true,
		"aten.permute.default":          true,
		"aten.select.int":               true,
		"aten.slice.Tensor":             true,
		"aten.split.Tensor":             true,
		"aten.split_with_sizes.default": true,
		"aten.squeeze.default":          true,
		"aten.squeeze.dim":              true,
		"aten.squeeze.dims":             true,
		"aten.t.default":                true,
		"aten.transpose.int":            true,
		"aten.unbind.int":               true,
		"aten.unflatten.int":            true,
		"aten.unsqueeze.default":        true,
		"aten.view.default":             true,
		"aten.view.dtype":               true,
		"aten.view_as.default":          true,
	}

	pureCastKwargs = map[string]bool{
		"copy":          true,
		"dtype":         true,
		"memory_format": true,
		"non_blocking":  true,
	}

	// freshOutputImpureOps lists mutating ops whose return tensor is always a
	// fresh allocation independent of their mutated input storage.
	freshOutputImpureOps = map[string]bool{
		csa2DecodeAttentionWorkerOp: true,
	}
)

type ssaRewriteRule struct {
	// name identifies this rewrite rule in trace summaries and diagnostics.
	name string
	// priority orders rule evaluation within each pass. Lower values run first, and name breaks ties.
	priority int
	// catalogOp names the kernel catalog op required on the target device, or empty.
	catalogOp string
	// devices restricts the rule to listed normalized device types (such as "cuda" or "tpu"), or empty for all devices.
	devices []string
	// opNames restricts match calls to listed ops, or empty for all pure ops.
	opNames []string
	// pureOps lists pure, deterministic, non-mutating ops produced by this rule.
	// Registration adds each op to pureOps so the SSA engine treats it as pure without editing worker_ssa.go.
	pureOps []string
	// match inspects node and returns a candidate rewrite, or nil if unmatched.
	match func(g *ssaGraph, node *ssaNode) *ssaRewrite
	// matchBounded inspects node with an optional catalog max_rows bound when match is nil.
	matchBounded func(g *ssaGraph, node *ssaNode, maxRows int64, hasMaxRows bool) *ssaRewrite
}

type ssaGraph struct {
	// req is the immutable DefineFunctionRequest for this pass.
	req *pb.DefineFunctionRequest
	// numInputs is the total count of dynamic and bound input slots occupying 0..numInputs-1.
	numInputs uint32
	// boundInputs maps read-only bound input slots (< numInputs) to their non-zero session tensor handles.
	boundInputs map[uint32]uint64
	// nodes holds one ssaNode per op in topological execution order.
	nodes []ssaNode
	// slots stores per-slot metadata, producer node index, and consumer indices.
	slots []ssaSlotInfo
	// allowUnboundedGQARows permits gqa_attention matching beyond gqaAttentionMaxRows during speculative paged KV lowering.
	allowUnboundedGQARows bool
	// whileLoopGraphs caches parsed cond and body SSA graphs for WhileLoopOp nodes indexed by node idx.
	whileLoopGraphs map[int]whileLoopSubgraphs
}

type ssaSlotInfo struct {
	// meta is the static shape and dtype metadata for this slot.
	meta *pb.SlotMeta
	// producer is the index into ssaGraph.nodes defining this slot, or -1 for inputs.
	producer int
	// uses lists unique consumer indices into ssaGraph.nodes.
	uses []int
	// outputCount counts occurrences of this slot in req.OutputSlots.
	outputCount int
}

type ssaNode struct {
	// idx is this node's index in ssaGraph.nodes.
	idx int
	// op is the immutable protobuf operator from ssaGraph.req.
	op *pb.FunctionOp
	// outputs lists SSA slot IDs defined by this node in order.
	outputs []uint32
	// inputs lists deduplicated SSA slot IDs read by this node.
	inputs []uint32
	// pure reports whether op is allowlisted in pureOps without an "out" kwarg.
	pure bool
	// barrierEpoch groups consecutive pure nodes separated by no mutation barrier.
	barrierEpoch int
}

type slotReplacement struct {
	// oldSlot is the op-produced slot whose uses are redirected.
	oldSlot uint32
	// newSlot is the existing or newly emitted replacement slot.
	newSlot uint32
}

type ssaNewOp struct {
	// op is the replacement FunctionOp template.
	op *pb.FunctionOp
	// outputMeta holds static metadata for each slot produced by op.
	outputMeta []*pb.SlotMeta
	// tempStart is the first temporary slot ID assigned to op's outputs.
	tempStart uint32
}

type ssaRewrite struct {
	// anchor is the pure node before which replacement ops are inserted.
	anchor *ssaNode
	// matched lists existing nodes examined by the rule for barrier checks.
	matched []*ssaNode
	// replacedImpure lists impure barrier nodes whose side effects are subsumed by ops and must be removed.
	replacedImpure []*ssaNode
	// ops lists replacement ops inserted in order before anchor.
	ops []ssaNewOp
	// replacements records slot redirections in deterministic order.
	replacements []slotReplacement
	// extReads caches deduplicated existing slots read by ops, filled by validateRewrite.
	extReads []uint32
	// nextSlot allocates temporary slot IDs starting at len(g.slots).
	nextSlot uint32
	// ruleIdx records the index into rules that produced this rewrite during a pass.
	ruleIdx int
}

type slotPassState struct {
	// replaced reports whether an earlier rewrite in this pass redirected this slot.
	replaced bool
	// defIdx is the node index defining the replacement target (-1 for inputs).
	defIdx int
	// forwarded reports whether an earlier rewrite forwarded another slot to this slot.
	forwarded bool
	// earliestRead is 1 plus the smallest anchor index reading this slot, or 0 if unread.
	earliestRead int
}

func rootBoundInputs(req *pb.DefineFunctionRequest) map[uint32]uint64 {
	handles, dyn := req.GetBoundInputHandles(), req.GetNumInputs()
	if len(handles) == 0 || int64(dyn)+int64(len(handles)) > math.MaxUint32 {
		return nil
	}
	out := make(map[uint32]uint64, len(handles))
	for i, h := range handles {
		if h == 0 {
			return nil
		}
		out[dyn+uint32(i)] = h
	}
	return out
}

// newSSAGraph validates provenance, slot bounds, and SSA dominance, then builds
// an immutable ssaGraph with def-use links and mutation barrier epochs.
// WhileLoopOp nodes act as opaque mutation barriers in the enclosing graph.
func newSSAGraph(req *pb.DefineFunctionRequest) (*ssaGraph, bool) {
	ops, slotMeta := req.GetOps(), req.GetSlotMeta()
	if len(ops) == 0 || len(slotMeta) == 0 || slices.Contains(req.GetBoundInputHandles(), 0) || !provenanceValid(req) {
		return nil, false
	}
	totalInputs := int64(req.GetNumInputs()) + int64(len(req.GetBoundInputHandles()))
	if totalInputs > int64(len(slotMeta)) {
		return nil, false
	}
	total, opStart, opOuts := totalInputs, make([]int, len(ops)), make([]int, len(ops))
	for i, op := range ops {
		outCount, ok := opOutputCount(op)
		if !ok || outCount > int64(len(slotMeta))-total {
			return nil, false
		}
		opStart[i], opOuts[i] = int(total), int(outCount)
		total += outCount
	}
	if total != int64(len(slotMeta)) {
		return nil, false
	}
	g := &ssaGraph{req: req, numInputs: uint32(totalInputs), boundInputs: rootBoundInputs(req), nodes: make([]ssaNode, len(ops)), slots: make([]ssaSlotInfo, len(slotMeta))}
	for i, m := range slotMeta {
		g.slots[i] = ssaSlotInfo{meta: m, producer: -1}
	}
	epoch := 0
	for i, op := range ops {
		inputs, ok := collectOpValueSlots(op, uint32(opStart[i]))
		if !ok {
			return nil, false
		}
		pure := isPureOp(op)
		if !pure {
			epoch++
		}
		outs := make([]uint32, opOuts[i])
		for off := range outs {
			outs[off] = uint32(opStart[i] + off)
			g.slots[outs[off]].producer = i
		}
		g.nodes[i] = ssaNode{idx: i, op: op, outputs: outs, inputs: inputs, pure: pure, barrierEpoch: epoch}
		for _, in := range inputs {
			g.slots[in].uses = append(g.slots[in].uses, i)
		}
		if !pure {
			epoch++
		}
	}
	for _, s := range req.GetOutputSlots() {
		if int(s) >= len(g.slots) {
			return nil, false
		}
		g.slots[s].outputCount++
	}
	return g, true
}

func opOutputCount(op *pb.FunctionOp) (int64, bool) {
	if op == nil {
		return 0, false
	}
	if wl := op.GetWhileLoop(); wl != nil {
		n := int64(len(wl.GetCarriedSlots()))
		unpack := int64(op.GetUnpackOutputs())
		if op.GetOp() != "" || len(op.GetArgs()) != 0 || len(op.GetKwargs()) != 0 ||
			wl.GetCond() == nil || wl.GetBody() == nil || n == 0 || (unpack != 0 && unpack != n) {
			return 0, false
		}
		return n, true
	}
	return max(int64(op.GetUnpackOutputs()), 1), true
}

func validWithoutSlotMeta(req *pb.DefineFunctionRequest) bool {
	total := int64(req.GetNumInputs()) + int64(len(req.GetBoundInputHandles()))
	if total > math.MaxUint32 {
		return false
	}
	for _, op := range req.GetOps() {
		outCount, ok := opOutputCount(op)
		if !ok || outCount > math.MaxUint32-total {
			return false
		}
		if _, ok := collectOpValueSlots(op, uint32(total)); !ok {
			return false
		}
		total += outCount
	}
	return !slices.ContainsFunc(req.GetOutputSlots(), func(s uint32) bool { return int64(s) >= total })
}

func hasWhileLoop(ops []*pb.FunctionOp) bool {
	return slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool {
		return op.GetWhileLoop() != nil
	})
}

func validateProvenanceTable(p *pb.FunctionProvenance) (uint32, bool) {
	nP, nT, nS := uint32(len(p.GetModulePaths())), uint32(len(p.GetModuleTypes())), uint32(len(p.GetSourceLocations()))
	nM, nE := uint32(len(p.GetModules())), uint32(len(p.GetEntries()))
	for i, sc := range p.GetModules() {
		if sc.GetParentId() >= uint32(i+1) || sc.GetPathId() > nP || sc.GetTypeId() > nT {
			return 0, false
		}
	}
	if slices.ContainsFunc(p.GetEntries(), func(e *pb.OpProvenance) bool { return e.GetModuleId() > nM || e.GetSourceId() > nS }) {
		return 0, false
	}
	return nE, true
}

func provenanceValid(req *pb.DefineFunctionRequest) bool {
	nE, ok := validateProvenanceTable(req.GetProvenance())
	return ok && !slices.ContainsFunc(req.GetOps(), func(op *pb.FunctionOp) bool { return op.GetProvenanceId() > nE })
}

func isPureOp(op *pb.FunctionOp) bool {
	if op == nil || !pureOps[op.GetOp()] ||
		slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return kw.GetName() == "out" }) {
		return false
	}
	if op.GetOp() == "aten.scaled_dot_product_attention.default" {
		return sdpaIsPure(op)
	}
	return true
}

func isMayAliasOp(op *pb.FunctionOp) bool {
	if !isPureOp(op) {
		return false
	}
	n := op.GetOp()
	return alwaysAliasOps[n] || n == "aten._unsafe_view.default" || n == "aten.contiguous.default" ||
		n == "aten.flatten.using_ints" || n == "aten.reshape.default" || n == "aten.to.dtype" || n == "aten.to.dtype_layout"
}

func (g *ssaGraph) mayAliasNode(n *ssaNode) bool {
	if n == nil || !isMayAliasOp(n.op) {
		return false
	}
	opName := n.op.GetOp()
	if opName == "aten.to.dtype" || opName == "aten.to.dtype_layout" {
		if src, ok := firstSlotArg(n.op); ok && len(n.outputs) == 1 {
			sm, om := g.meta(src), g.meta(n.outputs[0])
			if sm != nil && om != nil && sm.GetDtype() != "" && om.GetDtype() != "" &&
				canonicalDtype(sm.GetDtype()) != canonicalDtype(om.GetDtype()) {
				return false
			}
		}
	}
	return true
}

func (g *ssaGraph) meta(slot uint32) *pb.SlotMeta {
	if int(slot) >= len(g.slots) {
		return nil
	}
	return g.slots[slot].meta
}

func (g *ssaGraph) producer(slot uint32) *ssaNode {
	if int(slot) >= len(g.slots) || g.slots[slot].producer < 0 {
		return nil
	}
	return &g.nodes[g.slots[slot].producer]
}

func (g *ssaGraph) uses(slot uint32) []*ssaNode {
	if int(slot) >= len(g.slots) {
		return nil
	}
	out := make([]*ssaNode, len(g.slots[slot].uses))
	for i, idx := range g.slots[slot].uses {
		out[i] = &g.nodes[idx]
	}
	return out
}

func (g *ssaGraph) useCount(slot uint32) int {
	if int(slot) >= len(g.slots) {
		return 0
	}
	return len(g.slots[slot].uses)
}

func (g *ssaGraph) isGraphOutput(slot uint32) bool {
	return int(slot) < len(g.slots) && g.slots[slot].outputCount > 0
}

func (g *ssaGraph) definedBefore(slot uint32, n *ssaNode) bool {
	return n != nil && int(slot) < len(g.slots) && (slot < g.numInputs || g.slots[slot].producer < n.idx)
}

func (g *ssaGraph) noBarrierBetween(a, b *ssaNode) bool {
	return a != nil && b != nil && a.pure && b.pure && a.barrierEpoch == b.barrierEpoch
}

func (g *ssaGraph) alwaysAliases(from, target uint32) bool {
	for cur := from; cur != target; {
		p := g.producer(cur)
		if p == nil || !isPureOp(p.op) || !alwaysAliasOps[p.op.GetOp()] {
			return false
		}
		src, ok := firstSlotArg(p.op)
		if !ok {
			return false
		}
		cur = src
	}
	return true
}

// stripTransparent peels pure alias, view, shape, or cast ops permitted by mode.
// Unless peelCrossBarrier is set, peeling stops at mutation barriers relative to
// at and fails closed when at is nil. It returns the base slot and peeled nodes
// from outermost to innermost.
func (g *ssaGraph) stripTransparent(slot uint32, at *ssaNode, mode ssaPeelMode) (uint32, []*ssaNode) {
	var peeled []*ssaNode
	for cur := slot; ; {
		p := g.producer(cur)
		if mode&peelCrossBarrier != 0 {
			if p == nil || !p.pure {
				return cur, peeled
			}
		} else if !g.noBarrierBetween(p, at) {
			return cur, peeled
		}
		src, ok := g.matchTransparentStep(p.op, cur, mode)
		if !ok {
			return cur, peeled
		}
		cur, peeled = src, append(peeled, p)
	}
}

func (g *ssaGraph) matchTransparentStep(op *pb.FunctionOp, cur uint32, mode ssaPeelMode) (uint32, bool) {
	if op.GetUnpackOutputs() != 0 {
		return 0, false
	}
	if mode&peelViews != 0 {
		n := op.GetOp()
		if alwaysAliasOps[n] || n == "aten.contiguous.default" || n == "aten.flatten.using_ints" || n == "aten.reshape.default" {
			return firstSlotArg(op)
		}
	}
	if mode&(peelCasts|peelFPCast) != 0 {
		if src, ok := parsePureCast(op); ok && sameValidShape(g.meta(src), g.meta(cur), false) &&
			(mode&peelCasts != 0 || (fusedAddRMSNormDtypes[g.meta(src).GetDtype()] && fusedAddRMSNormDtypes[g.meta(cur).GetDtype()])) {
			return src, true
		}
	}
	src, ok := firstSlotArg(op)
	if !ok {
		return 0, false
	}
	inMeta, outMeta := g.meta(src), g.meta(cur)
	same := sameValidShape(inMeta, outMeta, true)
	if mode&peelAliases != 0 && same && len(op.GetKwargs()) == 0 {
		switch op.GetOp() {
		case "aten.alias.default", "aten.detach.default":
			if len(op.GetArgs()) == 1 {
				return src, true
			}
		case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default":
			if len(op.GetArgs()) == 2 && isIntSeqArg(op.GetArgs()[1]) {
				return src, true
			}
		}
	}
	if mode&(peelFullSlice|peelSameCopies|peelShapeOps) != 0 && matchShapePeelStep(op, inMeta, outMeta, same, mode) {
		return src, true
	}
	return 0, false
}

func isIntSeqArg(a *pb.OpArg) bool {
	seq, ok := a.GetKind().(*pb.OpArg_SequenceVal)
	return ok && !slices.ContainsFunc(seq.SequenceVal.GetItems(), func(it *pb.OpArg) bool {
		_, okI := argInt(it)
		return !okI
	})
}

func matchShapePeelStep(op *pb.FunctionOp, inMeta, outMeta *pb.SlotMeta, same bool, mode ssaPeelMode) bool {
	if mode&peelFullSlice != 0 && op.GetOp() == "aten.slice.Tensor" && same {
		inS := inMeta.GetShape()
		b, ok := bindOp(op, "aten.slice.Tensor", 0, "self", "dim", "start", "end", "step")
		if ok && len(inS) > 0 {
			d, okD := 0, true
			if b[1] != nil {
				d, okD = argNormDim(b[1], len(inS))
			}
			end, okEnd := argInt(b[3])
			if okD && (isNoneArg(b[2]) || argIntEq(b[2], 0)) && (isNoneArg(b[3]) || (okEnd && end >= inS[d])) && (isNoneArg(b[4]) || argIntEq(b[4], 1)) {
				return true
			}
		}
	}
	if mode&peelSameCopies != 0 && same && (op.GetOp() == "aten.contiguous.default" || op.GetOp() == "aten.clone.default") {
		if _, ok := bindOp(op, op.GetOp(), 0, "self", "memory_format"); ok {
			return true
		}
	}
	if mode&peelShapeOps == 0 || inMeta == nil || outMeta == nil || inMeta.GetDtype() == "" || inMeta.GetDtype() != outMeta.GetDtype() {
		return false
	}
	inS, outS := inMeta.GetShape(), outMeta.GetShape()
	switch op.GetOp() {
	case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default":
		return len(op.GetArgs()) == 2 && len(op.GetKwargs()) == 0 && isIntSeqArg(op.GetArgs()[1])
	case "aten.unsqueeze.default":
		b, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim")
		if !ok || b[0] == nil || len(inS)+1 != len(outS) {
			return false
		}
		d, okD := argNormDim(b[1], len(outS))
		return okD && outS[d] == 1 && slices.Equal(inS[:d], outS[:d]) && slices.Equal(inS[d:], outS[d+1:])
	case "aten.expand.default":
		b, ok := bindOp(op, "aten.expand.default", 0, "self", "size", "implicit")
		if !ok || b[0] == nil || b[1] == nil || len(inS) > len(outS) || (b[2] != nil && !isKind[*pb.OpArg_BoolVal](b[2])) {
			return false
		}
		seq, okSeq := b[1].GetKind().(*pb.OpArg_SequenceVal)
		if !okSeq || len(seq.SequenceVal.GetItems()) != len(outS) {
			return false
		}
		off := len(outS) - len(inS)
		for j, item := range seq.SequenceVal.GetItems() {
			sz, okSz := argInt(item)
			if !okSz {
				return false
			}
			if j < off {
				if sz < 0 || sz != outS[j] {
					return false
				}
			} else if sz == -1 {
				if inS[j-off] < 0 || inS[j-off] != outS[j] {
					return false
				}
			} else if sz < 0 || sz != outS[j] || (inS[j-off] != 1 && inS[j-off] != outS[j]) {
				return false
			}
		}
		return true
	}
	return false
}

func sameValidShape(a, b *pb.SlotMeta, matchDtype bool) bool {
	return a != nil && b != nil && a.GetDtype() != "" && b.GetDtype() != "" &&
		(!matchDtype || a.GetDtype() == b.GetDtype()) &&
		!slices.ContainsFunc(a.GetShape(), func(d int64) bool { return d < 0 }) && slices.Equal(a.GetShape(), b.GetShape())
}

func validMeta(m *pb.SlotMeta, rank int) bool {
	return m != nil && m.GetDtype() != "" && len(m.GetShape()) == rank &&
		!slices.ContainsFunc(m.GetShape(), func(d int64) bool { return d < 0 })
}

func normDim(d int64, rank int) int {
	if d < 0 {
		d += int64(rank)
	}
	if d < 0 || d >= int64(rank) {
		return -1
	}
	return int(d)
}

func firstSlotArg(op *pb.FunctionOp) (uint32, bool) {
	if len(op.GetArgs()) > 0 {
		if a, ok := op.GetArgs()[0].GetKind().(*pb.OpArg_ValueSlot); ok {
			return a.ValueSlot, true
		}
	}
	return 0, false
}

func parsePureCast(op *pb.FunctionOp) (uint32, bool) {
	src, ok := firstSlotArg(op)
	if !ok {
		return 0, false
	}
	if op.GetOp() == "aten.to.dtype" {
		return src, len(op.GetArgs()) <= 5 &&
			!slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return !pureCastKwargs[kw.GetName()] })
	}
	if (op.GetOp() != "aten._to_copy.default" && op.GetOp() != "aten.to.dtype_layout") || len(op.GetArgs()) != 1 {
		return 0, false
	}
	return src, !slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool {
		if pureCastKwargs[kw.GetName()] {
			return false
		}
		v := kw.GetValue()
		_, isNone := v.GetKind().(*pb.OpArg_NoneVal)
		isNone = isNone || v == nil || v.GetKind() == nil
		switch kw.GetName() {
		case "pin_memory":
			b, ok := v.GetKind().(*pb.OpArg_BoolVal)
			return !isNone && !(ok && !b.BoolVal)
		case "layout":
			l, ok := v.GetKind().(*pb.OpArg_LayoutVal)
			return !isNone && !(ok && l.LayoutVal == "strided")
		case "device":
			d, ok := v.GetKind().(*pb.OpArg_DeviceVal)
			return !isNone && !(ok && d.DeviceVal == "")
		}
		return true
	})
}

func (g *ssaGraph) newRewrite(anchor *ssaNode, matched ...*ssaNode) *ssaRewrite {
	return &ssaRewrite{anchor: anchor, matched: append([]*ssaNode(nil), matched...), nextSlot: uint32(len(g.slots))}
}

func (rw *ssaRewrite) emit(op *pb.FunctionOp, outputMeta ...*pb.SlotMeta) []uint32 {
	start, n := rw.nextSlot, max(int(op.GetUnpackOutputs()), 1)
	rw.ops = append(rw.ops, ssaNewOp{op: op, outputMeta: append([]*pb.SlotMeta(nil), outputMeta...), tempStart: start})
	outs := make([]uint32, n)
	for i := range n {
		outs[i] = start + uint32(i)
	}
	rw.nextSlot += uint32(n)
	return outs
}

func (rw *ssaRewrite) replaceSlot(oldSlot, newSlot uint32) {
	if i := rw.replaceIndex(oldSlot); i >= 0 {
		rw.replacements[i].newSlot = newSlot
		return
	}
	rw.replacements = append(rw.replacements, slotReplacement{oldSlot: oldSlot, newSlot: newSlot})
}

func (rw *ssaRewrite) replaceIndex(oldSlot uint32) int {
	return slices.IndexFunc(rw.replacements, func(r slotReplacement) bool { return r.oldSlot == oldSlot })
}

func (rw *ssaRewrite) opDefining(slot uint32) *pb.FunctionOp {
	for _, spec := range rw.ops {
		n := uint32(max(int(spec.op.GetUnpackOutputs()), 1))
		if slot >= spec.tempStart && slot < spec.tempStart+n {
			return spec.op
		}
	}
	return nil
}

func (g *ssaGraph) validateRewrite(rw *ssaRewrite) bool {
	if rw == nil || rw.anchor == nil || !rw.anchor.pure || len(rw.replacements) == 0 {
		return false
	}
	epoch := rw.anchor.barrierEpoch
	var replacedImp *ssaNode
	if len(rw.replacedImpure) == 0 {
		if slices.ContainsFunc(rw.matched, func(m *ssaNode) bool { return m == nil || !m.pure || m.barrierEpoch != epoch }) {
			return false
		}
	} else {
		if len(rw.replacedImpure) != 1 || len(rw.ops) == 0 {
			return false
		}
		replacedImp = rw.replacedImpure[0]
		if replacedImp == nil || replacedImp.pure || replacedImp.idx >= rw.anchor.idx || replacedImp.barrierEpoch != epoch-1 {
			return false
		}
		if slices.ContainsFunc(replacedImp.outputs, g.isGraphOutput) {
			return false
		}
		prevEpoch := replacedImp.barrierEpoch - 1
		if slices.ContainsFunc(rw.matched, func(m *ssaNode) bool {
			return m == nil || !m.pure || (m.barrierEpoch != epoch && m.barrierEpoch != prevEpoch)
		}) {
			return false
		}
	}
	existingSlots, maxProv := uint32(len(g.slots)), uint32(len(g.req.GetProvenance().GetEntries()))
	rw.extReads = rw.extReads[:0]
	for _, spec := range rw.ops {
		if spec.op == nil || spec.op.GetWhileLoop() != nil || len(spec.outputMeta) != max(int(spec.op.GetUnpackOutputs()), 1) || spec.op.GetProvenanceId() > maxProv {
			return false
		}
		inputs, ok := collectOpValueSlots(spec.op, spec.tempStart)
		if !ok {
			return false
		}
		for _, in := range inputs {
			if in < existingSlots {
				if rw.replaceIndex(in) >= 0 || !g.definedBefore(in, rw.anchor) || (replacedImp != nil && g.producer(in) == replacedImp) {
					return false
				}
				if !slices.Contains(rw.extReads, in) {
					rw.extReads = append(rw.extReads, in)
				}
			}
		}
	}
	return g.validateReplacements(rw, existingSlots, epoch)
}

func (g *ssaGraph) validateReplacements(rw *ssaRewrite, existingSlots uint32, epoch int) bool {
	targetCount := make(map[uint32]int, len(rw.replacements))
	for _, r := range rw.replacements {
		targetCount[r.newSlot]++
	}
	for _, r := range rw.replacements {
		if r.oldSlot < g.numInputs || r.oldSlot >= existingSlots || r.newSlot == r.oldSlot ||
			r.newSlot >= rw.nextSlot || rw.replaceIndex(r.newSlot) >= 0 {
			return false
		}
		prod := g.producer(r.oldSlot)
		if prod == nil || !prod.pure || prod.barrierEpoch != epoch {
			return false
		}
		preservesAlias := false
		if r.newSlot >= existingSlots {
			if slices.ContainsFunc(g.uses(r.oldSlot), func(u *ssaNode) bool { return u.idx < rw.anchor.idx }) {
				return false
			}
		} else {
			if !g.definedBefore(r.newSlot, prod) {
				return false
			}
			preservesAlias = g.alwaysAliases(r.oldSlot, r.newSlot)
		}
		if (g.mayAliasNode(prod) || r.newSlot < existingSlots || targetCount[r.newSlot] > 1) && !preservesAlias &&
			!g.safeToBreakAlias(r.oldSlot, rw) &&
			(targetCount[r.newSlot] != 1 || !g.isolatedAliasOfFresh(r.oldSlot, r.newSlot, existingSlots, rw, epoch)) {
			return false
		}
	}
	return true
}

func (g *ssaGraph) isolatedAliasOfFresh(oldSlot, newSlot, existingSlots uint32, rw *ssaRewrite, epoch int) bool {
	if !rw.isIsolatedFreshSlot(newSlot, existingSlots) {
		return false
	}
	for cur := oldSlot; ; {
		p := g.producer(cur)
		if p == nil || !p.pure || p.barrierEpoch != epoch || p.op.GetUnpackOutputs() != 0 {
			return false
		}
		if !g.mayAliasNode(p) {
			return true
		}
		src, ok := firstSlotArg(p.op)
		if !ok || src < g.numInputs || g.isGraphOutput(src) || slices.Contains(rw.extReads, src) {
			return false
		}
		if len(g.slots[src].uses) != 1 || g.slots[src].uses[0] != p.idx {
			return false
		}
		cur = src
	}
}

func (rw *ssaRewrite) isIsolatedFreshSlot(slot, existingSlots uint32) bool {
	for cur := slot; ; {
		if cur < existingSlots {
			return false
		}
		op := rw.opDefining(cur)
		if op == nil {
			return false
		}
		if freshOutputImpureOps[op.GetOp()] {
			return true
		}
		if !isPureOp(op) {
			return false
		}
		if !isMayAliasOp(op) {
			return true
		}
		src, ok := selfSlotArg(op)
		if op.GetUnpackOutputs() != 0 || !ok || src < existingSlots || rw.tempUseCount(src) != 1 {
			return false
		}
		cur = src
	}
}

func (rw *ssaRewrite) tempUseCount(slot uint32) int {
	uses := 0
	for _, spec := range rw.ops {
		if inputs, ok := collectOpValueSlots(spec.op, spec.tempStart); ok && slices.Contains(inputs, slot) {
			uses++
		}
	}
	for _, r := range rw.replacements {
		if r.newSlot == slot {
			uses++
		}
	}
	return uses
}

func (g *ssaGraph) safeToBreakAlias(slot uint32, rw *ssaRewrite) bool {
	queue, seen := []uint32{slot}, map[uint32]bool{slot: true}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		if g.isGraphOutput(cur) {
			return false
		}
		for _, u := range g.uses(cur) {
			if u.pure && len(u.outputs) > 0 && !slices.ContainsFunc(u.outputs, func(o uint32) bool { return rw.replaceIndex(o) < 0 }) {
				continue
			}
			if !u.pure || u.barrierEpoch != rw.anchor.barrierEpoch {
				return false
			}
			if g.mayAliasNode(u) {
				for _, out := range u.outputs {
					if !seen[out] {
						seen[out] = true
						queue = append(queue, out)
					}
				}
			}
		}
	}
	return true
}

func countRewrites(summary []*pb.FunctionRewriteRuleInfo) int {
	total := 0
	for _, info := range summary {
		total += int(info.GetAppliedCount())
	}
	return total
}

// rewriteDefineFunctionWithRuleSummary runs rules over req and any nested
// WhileLoopOp subgraphs until convergence (bounded by maxRewritePasses and
// maxSubgraphDepth) and returns per-rule match counts in deterministic rule
// registration order. It leaves req untouched and returns nil when validation
// fails, rebuildGraph fails, or no rule fires.
func rewriteDefineFunctionWithRuleSummary(req *pb.DefineFunctionRequest, rules []ssaRewriteRule) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo) {
	if len(rules) == 0 {
		return req, nil
	}
	counts := make([]uint32, len(rules))
	rewritten, changed := rewriteDefineFunctionAtDepth(req, rootBoundInputs(req), rules, 0, counts)
	if !changed {
		return req, nil
	}
	indexByName := make(map[string]int, len(rules))
	summary := make([]*pb.FunctionRewriteRuleInfo, 0, len(rules))
	for i, count := range counts {
		if count == 0 {
			continue
		}
		name := rules[i].name
		if idx, exists := indexByName[name]; exists {
			summary[idx].AppliedCount += count
			continue
		}
		indexByName[name] = len(summary)
		summary = append(summary, &pb.FunctionRewriteRuleInfo{
			Rule:         name,
			AppliedCount: count,
		})
	}
	return rewritten, summary
}

func rewriteDefineFunctionAtDepth(
	req *pb.DefineFunctionRequest,
	boundInputs map[uint32]uint64,
	rules []ssaRewriteRule,
	depth int,
	counts []uint32,
) (*pb.DefineFunctionRequest, bool) {
	if depth > maxSubgraphDepth || len(req.GetOps()) == 0 || slices.Contains(req.GetBoundInputHandles(), 0) || !provenanceValid(req) {
		return req, false
	}
	localCounts := make([]uint32, len(rules))
	cur, changed := req, false
	if len(req.GetSlotMeta()) > 0 {
		for pass := range maxRewritePasses {
			g, ok := newSSAGraph(cur)
			if !ok {
				if pass == 0 {
					return req, false
				}
				break
			}
			g.boundInputs = boundInputs
			applied := collectPassRewrites(g, rules)
			if len(applied) == 0 {
				break
			}
			next, ok := rebuildGraph(g, applied)
			if !ok {
				return req, false
			}
			for _, rw := range applied {
				localCounts[rw.ruleIdx]++
			}
			cur, changed = next, true
		}
	} else if !hasWhileLoop(req.GetOps()) || !validWithoutSlotMeta(req) {
		return req, false
	}
	if depth < maxSubgraphDepth && hasWhileLoop(cur.GetOps()) {
		var subChanged bool
		cur, subChanged = rewriteWhileLoopSubgraphs(cur, boundInputs, changed, rules, depth+1, localCounts)
		changed = changed || subChanged
	}
	if !changed {
		return req, false
	}
	for i, c := range localCounts {
		counts[i] += c
	}
	return cur, true
}

func rewriteWhileLoopSubgraphs(
	req *pb.DefineFunctionRequest,
	parentBound map[uint32]uint64,
	owned bool,
	rules []ssaRewriteRule,
	childDepth int,
	counts []uint32,
) (*pb.DefineFunctionRequest, bool) {
	out, changed := req, false
	ensureOwned := func() *pb.DefineFunctionRequest {
		if !owned {
			out = proto.CloneOf(out)
			owned = true
		}
		return out
	}
	outerBound := analyzeOuterBoundHandles(req, parentBound, childDepth-1)
	prov := req.GetProvenance()
	for i, op := range req.GetOps() {
		wl := op.GetWhileLoop()
		if wl == nil {
			continue
		}
		expectedInputs := int64(len(wl.GetCarriedSlots())) + int64(len(wl.GetInvariantSlots()))
		childBound := outerBound.whileLoopBoundInputs(wl)
		if cond := wl.GetCond(); int64(cond.GetNumInputs()) == expectedInputs && len(cond.GetOutputSlots()) == 1 {
			if rewritten, ok := rewriteSubgraph(cond, childBound, prov, rules, childDepth, counts); ok {
				ensureOwned().Ops[i].WhileLoop.Cond = rewritten
				changed = true
			}
		}
		if body := wl.GetBody(); int64(body.GetNumInputs()) == expectedInputs && len(body.GetOutputSlots()) == len(wl.GetCarriedSlots()) {
			if rewritten, ok := rewriteSubgraph(body, childBound, prov, rules, childDepth, counts); ok {
				ensureOwned().Ops[i].WhileLoop.Body = rewritten
				changed = true
			}
		}
	}
	return out, changed
}

func rewriteSubgraph(
	sub *pb.FunctionSubgraph,
	boundInputs map[uint32]uint64,
	prov *pb.FunctionProvenance,
	rules []ssaRewriteRule,
	depth int,
	counts []uint32,
) (*pb.FunctionSubgraph, bool) {
	subReq := &pb.DefineFunctionRequest{
		NumInputs:   sub.GetNumInputs(),
		Ops:         sub.GetOps(),
		OutputSlots: sub.GetOutputSlots(),
		SlotMeta:    sub.GetSlotMeta(),
		Provenance:  prov,
	}
	rewritten, changed := rewriteDefineFunctionAtDepth(subReq, boundInputs, rules, depth, counts)
	if !changed {
		return sub, false
	}
	return &pb.FunctionSubgraph{
		NumInputs:   sub.GetNumInputs(),
		Ops:         rewritten.GetOps(),
		OutputSlots: rewritten.GetOutputSlots(),
		SlotMeta:    rewritten.GetSlotMeta(),
	}, true
}

type outerBoundProvenance struct {
	// bound maps bound inputs and single-handle foldable transforms to their bound handle.
	bound map[uint32]uint64
	// alias maps slots that may alias a bound input or foldable transform to that handle.
	alias map[uint32]uint64
	// tainted records bound handles that may be mutated or returned through a WhileLoopOp body output.
	tainted map[uint64]bool
}

func analyzeOuterBoundHandles(req *pb.DefineFunctionRequest, parentBound map[uint32]uint64, depth int) *outerBoundProvenance {
	totalInputs := int64(req.GetNumInputs()) + int64(len(req.GetBoundInputHandles()))
	if len(parentBound) == 0 || totalInputs > math.MaxUint32 {
		return nil
	}
	p := &outerBoundProvenance{bound: maps.Clone(parentBound), alias: maps.Clone(parentBound), tainted: map[uint64]bool{}}
	slotBudget := int64(maxBoundAliasSlots)
	if _, ok := scanBoundAliases(req.GetOps(), uint32(totalInputs), req.GetSlotMeta(), p.alias, p.bound, depth, &slotBudget, p.tainted); !ok {
		return nil
	}
	return p
}

func (p *outerBoundProvenance) whileLoopBoundInputs(wl *pb.WhileLoopOp) map[uint32]uint64 {
	if p == nil {
		return nil
	}
	carried := make(map[uint64]bool)
	for _, s := range wl.GetCarriedSlots() {
		if h := p.alias[s]; h != 0 {
			carried[h] = true
		}
	}
	nCarried := len(wl.GetCarriedSlots())
	var child map[uint32]uint64
	for j, s := range wl.GetInvariantSlots() {
		if h := p.bound[s]; h != 0 && !p.tainted[h] && !carried[h] {
			if child == nil {
				child = make(map[uint32]uint64)
			}
			child[uint32(nCarried+j)] = h
		}
	}
	return child
}

func scanBoundAliases(ops []*pb.FunctionOp, startSlot uint32, slotMeta []*pb.SlotMeta, alias, bound map[uint32]uint64, depth int, slotBudget *int64, tainted map[uint64]bool) (uint32, bool) {
	if depth > maxSubgraphDepth {
		return 0, false
	}
	limit := int64(math.MaxUint32)
	if len(slotMeta) > 0 && int64(len(slotMeta)) < limit {
		limit = int64(len(slotMeta))
	}
	if int64(startSlot) > limit {
		return 0, false
	}
	curSlot := startSlot
	for _, op := range ops {
		outCount, ok := opOutputCount(op)
		if !ok || outCount > limit-int64(curSlot) || outCount > *slotBudget {
			return 0, false
		}
		*slotBudget -= outCount
		if wl := op.GetWhileLoop(); wl != nil {
			if !scanWhileLoopAliases(wl, curSlot, alias, depth, slotBudget, tainted) {
				return 0, false
			}
		} else if inSlots, ok := collectOpValueSlots(op, curSlot); !ok {
			return 0, false
		} else if !isPureOp(op) {
			for _, s := range inSlots {
				if h := alias[s]; h != 0 {
					tainted[h] = true
				}
			}
		} else {
			if isMayAliasOp(op) {
				if src, ok := selfSlotArg(op); !ok {
					for _, s := range inSlots {
						if h := alias[s]; h != 0 {
							tainted[h] = true
						}
					}
				} else if h := alias[src]; h != 0 {
					for off := range outCount {
						alias[curSlot+uint32(off)] = h
					}
				}
			}
			if bound != nil && isFoldableWeightOp(op) && len(inSlots) > 0 {
				if h := bound[inSlots[0]]; h != 0 && !slices.ContainsFunc(inSlots[1:], func(s uint32) bool { return bound[s] != h }) {
					for off := range outCount {
						slot := curSlot + uint32(off)
						bound[slot], alias[slot] = h, h
					}
				}
			}
		}
		curSlot += uint32(outCount)
	}
	if len(slotMeta) > 0 && int64(curSlot) != int64(len(slotMeta)) {
		return 0, false
	}
	return curSlot, true
}

func scanWhileLoopAliases(wl *pb.WhileLoopOp, curSlot uint32, alias map[uint32]uint64, depth int, slotBudget *int64, tainted map[uint64]bool) bool {
	nCarried, watched := len(wl.GetCarriedSlots()), map[uint32]uint64{}
	for k, s := range wl.GetCarriedSlots() {
		if s >= curSlot {
			return false
		}
		if h := alias[s]; h != 0 {
			// Zero iterations return the carried input unchanged.
			watched[uint32(k)], alias[curSlot+uint32(k)] = h, h
		}
	}
	for j, s := range wl.GetInvariantSlots() {
		if s >= curSlot {
			return false
		}
		if h := alias[s]; h != 0 {
			watched[uint32(nCarried+j)] = h
		}
	}
	if len(watched) == 0 {
		return true
	}
	taintAll := func() {
		for _, h := range watched {
			tainted[h] = true
		}
	}
	expected, cond, body := int64(nCarried)+int64(len(wl.GetInvariantSlots())), wl.GetCond(), wl.GetBody()
	if int64(cond.GetNumInputs()) != expected || len(cond.GetOutputSlots()) != 1 ||
		int64(body.GetNumInputs()) != expected || len(body.GetOutputSlots()) != nCarried ||
		int64(len(watched))*2 > *slotBudget {
		taintAll()
		return true
	}
	*slotBudget -= int64(len(watched)) * 2
	if n, ok := scanBoundAliases(cond.GetOps(), cond.GetNumInputs(), cond.GetSlotMeta(), maps.Clone(watched), nil, depth+1, slotBudget, tainted); !ok || cond.GetOutputSlots()[0] >= n {
		taintAll()
	}
	bodyAlias := maps.Clone(watched)
	bodySlots, ok := scanBoundAliases(body.GetOps(), body.GetNumInputs(), body.GetSlotMeta(), bodyAlias, nil, depth+1, slotBudget, tainted)
	if !ok || slices.ContainsFunc(body.GetOutputSlots(), func(s uint32) bool { return s >= bodySlots }) {
		taintAll()
		return true
	}
	for _, out := range body.GetOutputSlots() {
		if h := bodyAlias[out]; h != 0 {
			tainted[h] = true
		}
	}
	return true
}

func rewriteNodeSpan(rw *ssaRewrite) [2]int {
	lo, hi := rw.anchor.idx, rw.anchor.idx
	for _, m := range rw.matched {
		lo, hi = min(lo, m.idx), max(hi, m.idx)
	}
	for _, imp := range rw.replacedImpure {
		lo, hi = min(lo, imp.idx), max(hi, imp.idx)
	}
	return [2]int{lo, hi}
}

func collectPassRewrites(g *ssaGraph, rules []ssaRewriteRule) []*ssaRewrite {
	existingSlots := uint32(len(g.slots))
	claimedAnchor, claimedImpure, state := make(map[int]bool), make(map[int]bool), make(map[uint32]slotPassState)
	var applied []*ssaRewrite
	var impurePass bool
	var impureSpans [][2]int
	for i := range rules {
		rule := &rules[i]
		for nIdx := range g.nodes {
			n := &g.nodes[nIdx]
			if !n.pure || (len(rule.opNames) > 0 && !slices.Contains(rule.opNames, n.op.GetOp())) {
				continue
			}
			rw := rule.match(g, n)
			if !g.validateRewrite(rw) || claimedAnchor[rw.anchor.idx] {
				continue
			}
			hasImpure := len(rw.replacedImpure) > 0 || slices.ContainsFunc(rw.ops, func(o ssaNewOp) bool { return !isPureOp(o.op) })
			if len(applied) > 0 && (hasImpure != impurePass || (hasImpure && len(rw.replacedImpure) == 0)) {
				continue
			}
			var span [2]int
			if len(rw.replacedImpure) > 0 {
				if slices.ContainsFunc(rw.replacedImpure, func(imp *ssaNode) bool { return claimedImpure[imp.idx] }) {
					continue
				}
				span = rewriteNodeSpan(rw)
				if slices.ContainsFunc(impureSpans, func(s [2]int) bool { return !(span[1] < s[0] || s[1] < span[0]) }) {
					continue
				}
			}
			if !tryAcceptPassRewrite(g, rw, existingSlots, state) {
				continue
			}
			rw.ruleIdx = i
			claimedAnchor[rw.anchor.idx] = true
			for _, imp := range rw.replacedImpure {
				claimedImpure[imp.idx] = true
			}
			applied = append(applied, rw)
			if hasImpure {
				impurePass = true
				if len(rw.replacedImpure) == 0 {
					return applied
				}
				impureSpans = append(impureSpans, span)
			}
		}
	}
	return applied
}

func tryAcceptPassRewrite(g *ssaGraph, rw *ssaRewrite, existingSlots uint32, state map[uint32]slotPassState) bool {
	for _, in := range rw.extReads {
		if st := state[in]; st.replaced && st.defIdx >= rw.anchor.idx {
			return false
		}
	}
	for _, r := range rw.replacements {
		defIdx := rw.anchor.idx
		if r.newSlot < existingSlots {
			defIdx = g.slots[r.newSlot].producer
		}
		if st := state[r.oldSlot]; st.replaced || st.forwarded || (st.earliestRead > 0 && defIdx >= st.earliestRead-1) ||
			(r.newSlot < existingSlots && state[r.newSlot].replaced) {
			return false
		}
	}
	for _, in := range rw.extReads {
		st := state[in]
		if st.earliestRead == 0 || rw.anchor.idx+1 < st.earliestRead {
			st.earliestRead = rw.anchor.idx + 1
		}
		state[in] = st
	}
	for _, r := range rw.replacements {
		stOld := state[r.oldSlot]
		stOld.replaced, stOld.defIdx = true, rw.anchor.idx
		if r.newSlot < existingSlots {
			stOld.defIdx = g.slots[r.newSlot].producer
			stNew := state[r.newSlot]
			stNew.forwarded = true
			state[r.newSlot] = stNew
		}
		state[r.oldSlot] = stOld
	}
	return true
}

func rebuildGraph(g *ssaGraph, applied []*ssaRewrite) (*pb.DefineFunctionRequest, bool) {
	existingSlots, totalSlots := uint32(len(g.slots)), uint32(len(g.slots))
	atAnchor, rwBase := make(map[int]*ssaRewrite, len(applied)), make(map[*ssaRewrite]uint32, len(applied))
	redirect, extraUses := make(map[uint32]uint32), make(map[uint32]int)
	for _, rw := range applied {
		atAnchor[rw.anchor.idx], rwBase[rw] = rw, totalSlots
		totalSlots += rw.nextSlot - existingSlots
		for _, r := range rw.replacements {
			dst := r.newSlot
			if dst >= existingSlots {
				dst = rwBase[rw] + (dst - existingSlots)
			} else {
				extraUses[dst]++
			}
			redirect[r.oldSlot] = dst
		}
		for _, in := range rw.extReads {
			extraUses[in]++
		}
	}
	dead := pruneDeadNodes(g, applied, redirect, extraUses)
	for _, rw := range applied {
		if slices.ContainsFunc(rw.replacedImpure, func(imp *ssaNode) bool { return !dead[imp.idx] }) {
			return nil, false
		}
	}
	slotMap, slotDefined := make([]uint32, totalSlots), make([]bool, totalSlots)
	newMeta := make([]*pb.SlotMeta, 0, len(g.slots))
	for i := range int(g.numInputs) {
		slotMap[i], slotDefined[i] = uint32(i), true
		newMeta = append(newMeta, proto.CloneOf(g.slots[i].meta))
	}
	resolve := func(s, base uint32) (uint32, bool) {
		if s >= existingSlots {
			s = base + (s - existingSlots)
		} else if dst, ok := redirect[s]; ok {
			s = dst
		}
		if int(s) >= len(slotDefined) || !slotDefined[s] {
			return 0, false
		}
		return slotMap[s], true
	}
	newOps, ok := emitRebuiltOps(g, atAnchor, rwBase, dead, existingSlots, slotMap, slotDefined, &newMeta, resolve)
	if !ok {
		return nil, false
	}
	newOutputs := make([]uint32, len(g.req.GetOutputSlots()))
	for i, s := range g.req.GetOutputSlots() {
		mapped, ok := resolve(s, 0)
		if !ok {
			return nil, false
		}
		newOutputs[i] = mapped
	}
	return &pb.DefineFunctionRequest{
		SessionId: g.req.GetSessionId(), Name: g.req.GetName(), NumInputs: g.req.GetNumInputs(),
		Ops: newOps, OutputSlots: newOutputs, Compile: g.req.GetCompile(), SlotMeta: newMeta,
		Provenance:        proto.CloneOf(g.req.GetProvenance()),
		CompileMode:       g.req.GetCompileMode(),
		BoundInputHandles: slices.Clone(g.req.GetBoundInputHandles()),
		BoundInputTiers:   slices.Clone(g.req.GetBoundInputTiers()),
	}, true
}

func emitRebuiltOps(
	g *ssaGraph, atAnchor map[int]*ssaRewrite, rwBase map[*ssaRewrite]uint32, dead []bool,
	existingSlots uint32, slotMap []uint32, slotDefined []bool, newMeta *[]*pb.SlotMeta,
	resolve func(uint32, uint32) (uint32, bool),
) ([]*pb.FunctionOp, bool) {
	newOps := make([]*pb.FunctionOp, 0, len(g.nodes))
	emit := func(op *pb.FunctionOp, base uint32, define func()) bool {
		cloned := proto.CloneOf(op)
		if !visitOpValueSlots(cloned, func(s *uint32) bool {
			mapped, ok := resolve(*s, base)
			if ok {
				*s = mapped
			}
			return ok
		}) {
			return false
		}
		newOps = append(newOps, cloned)
		define()
		return true
	}
	for i := range g.nodes {
		if rw := atAnchor[i]; rw != nil {
			base := rwBase[rw]
			for _, spec := range rw.ops {
				if !emit(spec.op, base, func() {
					for off, m := range spec.outputMeta {
						slot := base + (spec.tempStart - existingSlots) + uint32(off)
						slotMap[slot], slotDefined[slot] = uint32(len(*newMeta)), true
						*newMeta = append(*newMeta, proto.CloneOf(m))
					}
				}) {
					return nil, false
				}
			}
		}
		if !dead[i] && !emit(g.nodes[i].op, 0, func() {
			for _, s := range g.nodes[i].outputs {
				slotMap[s], slotDefined[s] = uint32(len(*newMeta)), true
				*newMeta = append(*newMeta, proto.CloneOf(g.slots[s].meta))
			}
		}) {
			return nil, false
		}
	}
	return newOps, true
}

func pruneDeadNodes(g *ssaGraph, applied []*ssaRewrite, redirect map[uint32]uint32, extraUses map[uint32]int) []bool {
	dead := make([]bool, len(g.nodes))
	replacedImpure := make(map[int]bool)
	var worklist []int
	for _, rw := range applied {
		for _, r := range rw.replacements {
			if p := g.slots[r.oldSlot].producer; p >= 0 {
				worklist = append(worklist, p)
			}
		}
		for _, m := range rw.matched {
			worklist = append(worklist, m.idx)
		}
		for _, imp := range rw.replacedImpure {
			replacedImpure[imp.idx] = true
			worklist = append(worklist, imp.idx)
		}
	}
	for len(worklist) > 0 {
		idx := worklist[len(worklist)-1]
		worklist = worklist[:len(worklist)-1]
		if dead[idx] || (!g.nodes[idx].pure && !replacedImpure[idx]) || slices.ContainsFunc(g.nodes[idx].outputs, func(out uint32) bool {
			if _, replaced := redirect[out]; replaced {
				return false
			}
			return extraUses[out] > 0 || g.isGraphOutput(out) ||
				slices.ContainsFunc(g.slots[out].uses, func(u int) bool { return !dead[u] })
		}) {
			continue
		}
		dead[idx] = true
		for _, in := range g.nodes[idx].inputs {
			if p := g.slots[in].producer; p >= 0 && !dead[p] {
				worklist = append(worklist, p)
			}
		}
	}
	return dead
}

func collectOpValueSlots(op *pb.FunctionOp, limit uint32) ([]uint32, bool) {
	var slots []uint32
	return slots, visitOpValueSlots(op, func(slot *uint32) bool {
		if *slot >= limit {
			return false
		}
		if !slices.Contains(slots, *slot) {
			slots = append(slots, *slot)
		}
		return true
	})
}

func visitOpArgSlots(arg *pb.OpArg, fn func(*uint32) bool) bool {
	var walk func(*pb.OpArg, int) bool
	walk = func(a *pb.OpArg, depth int) bool {
		if a == nil {
			return true
		}
		if depth > maxFusionArgDepth {
			return false
		}
		switch k := a.GetKind().(type) {
		case *pb.OpArg_ValueSlot:
			return fn(&k.ValueSlot)
		case *pb.OpArg_SequenceVal:
			return !slices.ContainsFunc(k.SequenceVal.GetItems(), func(it *pb.OpArg) bool { return !walk(it, depth+1) })
		}
		return true
	}
	return walk(arg, 0)
}

func visitOpValueSlots(op *pb.FunctionOp, fn func(*uint32) bool) bool {
	if wl := op.GetWhileLoop(); wl != nil {
		for i := range wl.CarriedSlots {
			if !fn(&wl.CarriedSlots[i]) {
				return false
			}
		}
		for i := range wl.InvariantSlots {
			if !fn(&wl.InvariantSlots[i]) {
				return false
			}
		}
		return true
	}
	return !slices.ContainsFunc(op.GetArgs(), func(a *pb.OpArg) bool { return !visitOpArgSlots(a, fn) }) &&
		!slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return !visitOpArgSlots(kw.GetValue(), fn) })
}
