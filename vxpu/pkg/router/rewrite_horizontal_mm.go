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
	"cmp"
	"math"
	"slices"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const horizontalMMRuleName = "horizontal_mm"

func init() {
	registerRewriteRule(ssaRewriteRule{
		name: horizontalMMRuleName, priority: 10, devices: []string{"cuda", "tpu"},
		opNames: []string{"aten.mm.default", "aten.addmm.default"}, match: matchHorizontalMM,
	})
}

type horizontalMMMember struct {
	// node is the pure aten.mm.default or aten.addmm.default SSA node in the fused group.
	node *ssaNode
	// baseSlot is the peeled activation source slot shared across the group.
	baseSlot uint32
	// x2dSlot is the earliest-defined [M, K] slot along this member's peeled activation chain.
	x2dSlot uint32
	// wSlot is the [K, N] RHS operand slot read by node.
	wSlot uint32
	// biasSlot is the 1D [N] bias operand slot when hasBias is true.
	biasSlot uint32
	// hasBias reports whether node is an aten.addmm.default projection.
	hasBias bool
	// rawWeight is the pre-transpose [N, K] weight slot when hasRawWeight is true.
	rawWeight uint32
	// hasRawWeight reports whether wSlot is a pure 2D transpose of rawWeight.
	hasRawWeight bool
	// n is the output column width of this projection.
	n int64
}

// matchHorizontalMM fuses sibling aten.mm.default or aten.addmm.default
// projections that share an activation input. It stays in plain Go instead of a
// +ssa:rule struct because its seed is a single projection while the pass
// performs unbounded N-way sibling grouping, arbitrary-depth bound-weight
// reachability, and joint multi-member anchor scheduling.
func matchHorizontalMM(g *ssaGraph, seed *ssaNode) *ssaRewrite {
	if len(g.boundInputs) == 0 || hasWhileLoop(g.req.GetOps()) {
		return nil
	}
	first, mDim, kDim, dtype, ok := parseHorizontalMM(g, seed)
	if !ok || !boundInputsValid(g, first) || (mDim == 1 && !sharedSplitOutputSafe(g, first.node.outputs[0])) {
		return nil
	}
	cands := findSiblingMMs(g, first.baseSlot, seed)
	group, x2d, useT, sumN := []horizontalMMMember{first}, first.x2dSlot, first.hasRawWeight, first.n
	var anchor *ssaNode
	for _, u := range cands {
		cand, cm, ck, cdt, ok := parseHorizontalMM(g, u)
		if !ok || cand.baseSlot != first.baseSlot || cm != mDim || ck != kDim || cdt != dtype ||
			cand.n > math.MaxInt64-sumN || !boundInputsValid(g, cand) ||
			(cm == 1 && !sharedSplitOutputSafe(g, cand.node.outputs[0])) {
			continue
		}
		nextX2d := x2d
		if g.slots[cand.x2dSlot].producer < g.slots[x2d].producer {
			nextX2d = cand.x2dSlot
		}
		nextUseT, nextGroup := useT && cand.hasRawWeight, append(slices.Clip(group), cand)
		if nextAnchor, ok := pickHorizontalMMAnchor(g, nextX2d, nextGroup, nextUseT); ok {
			group, x2d, useT, sumN, anchor = nextGroup, nextX2d, nextUseT, sumN+cand.n, nextAnchor
		}
	}
	if len(group) < 2 || anchor == nil {
		return nil
	}
	return emitHorizontalMM(g, anchor, x2d, mDim, kDim, sumN, dtype, group, useT)
}

func boundInputsValid(g *ssaGraph, mem horizontalMMMember) bool {
	return derivesFromBoundWeights(g, mem.wSlot) && (!mem.hasBias || derivesFromBoundWeights(g, mem.biasSlot))
}

func emitHorizontalMM(g *ssaGraph, anchor *ssaNode, x2d uint32, mDim, kDim, sumN int64, dtype string, group []horizontalMMMember, useT bool) *ssaRewrite {
	hasBias := group[0].hasBias
	mmNodes, catArgs := make([]*ssaNode, len(group)), make([]*pb.OpArg, len(group))
	var biasCatArgs []*pb.OpArg
	if hasBias {
		biasCatArgs = make([]*pb.OpArg, len(group))
	}
	splitSizes, outMetas := make([]*pb.OpArg, len(group)), make([]*pb.SlotMeta, len(group))
	for i, mem := range group {
		mmNodes[i], splitSizes[i], outMetas[i] = mem.node, intOpArg(mem.n), g.meta(mem.node.outputs[0])
		if useT {
			catArgs[i] = opSlotArg(mem.rawWeight)
		} else {
			catArgs[i] = opSlotArg(mem.wSlot)
		}
		if hasBias {
			biasCatArgs[i] = opSlotArg(mem.biasSlot)
		}
	}
	prov, rw := firstProvenance(mmNodes...), g.newRewrite(anchor, mmNodes...)
	seq := func(items []*pb.OpArg) *pb.OpArg {
		return &pb.OpArg{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: items}}}
	}
	var wFused uint32
	if useT {
		// Pack [N_i, K] bound weights along dim 0 and apply one transpose so
		// worker constant folding caches a single contiguous [sumN, K] tensor.
		wCat := rw.emit(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seq(catArgs), intOpArg(0)}, ProvenanceId: prov}, &pb.SlotMeta{Shape: []int64{sumN, kDim}, Dtype: dtype})[0]
		wFused = rw.emit(&pb.FunctionOp{Op: "aten.t.default", Args: []*pb.OpArg{opSlotArg(wCat)}, ProvenanceId: prov}, &pb.SlotMeta{Shape: []int64{kDim, sumN}, Dtype: dtype})[0]
	} else {
		wFused = rw.emit(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seq(catArgs), intOpArg(1)}, ProvenanceId: prov}, &pb.SlotMeta{Shape: []int64{kDim, sumN}, Dtype: dtype})[0]
	}
	var yFused uint32
	if hasBias {
		bFused := rw.emit(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seq(biasCatArgs), intOpArg(0)}, ProvenanceId: prov}, &pb.SlotMeta{Shape: []int64{sumN}, Dtype: dtype})[0]
		yFused = rw.emit(&pb.FunctionOp{Op: "aten.addmm.default", Args: []*pb.OpArg{opSlotArg(bFused), opSlotArg(x2d), opSlotArg(wFused)}, ProvenanceId: prov}, &pb.SlotMeta{Shape: []int64{mDim, sumN}, Dtype: dtype})[0]
	} else {
		yFused = rw.emit(&pb.FunctionOp{Op: "aten.mm.default", Args: []*pb.OpArg{opSlotArg(x2d), opSlotArg(wFused)}, ProvenanceId: prov}, &pb.SlotMeta{Shape: []int64{mDim, sumN}, Dtype: dtype})[0]
	}
	splits := rw.emit(&pb.FunctionOp{Op: "aten.split_with_sizes.default", UnpackOutputs: uint32(len(group)), Args: []*pb.OpArg{opSlotArg(yFused), seq(splitSizes), intOpArg(1)}, ProvenanceId: prov}, outMetas...)
	for i, mem := range group {
		out := splits[i]
		if mDim > 1 {
			// Dim-1 slices of an M > 1 matmul have stride (sumN, 1); materialize
			// contiguous, independent [M, N_i] outputs so all downstream views and
			// consumers see the exact same layout contract as aten.mm.default.
			out = rw.emit(&pb.FunctionOp{Op: "aten.contiguous.default", Args: []*pb.OpArg{opSlotArg(out)}, ProvenanceId: prov}, outMetas[i])[0]
		}
		rw.replaceSlot(mem.node.outputs[0], out)
	}
	return rw
}

func parseHorizontalMM(g *ssaGraph, node *ssaNode) (horizontalMMMember, int64, int64, string, bool) {
	var lhs, rhs, bias uint32
	var hasBias, ok bool
	switch node.op.GetOp() {
	case "aten.mm.default":
		lhs, rhs, ok = matchBinaryOp(node.op, "aten.mm.default")
	case "aten.addmm.default":
		bias, lhs, rhs, ok = matchUnitAddMM(node.op)
		hasBias = ok
	default:
		return horizontalMMMember{}, 0, 0, "", false
	}
	if !ok {
		return horizontalMMMember{}, 0, 0, "", false
	}
	lm, rm, om := g.meta(lhs), g.meta(rhs), g.meta(node.outputs[0])
	if !validMeta(lm, 2) || !validMeta(rm, 2) || !validMeta(om, 2) {
		return horizontalMMMember{}, 0, 0, "", false
	}
	dtype, m, k, wk, n := lm.GetDtype(), lm.GetShape()[0], lm.GetShape()[1], rm.GetShape()[0], rm.GetShape()[1]
	if (!fusedAddRMSNormDtypes[dtype] && dtype != "float64") || rm.GetDtype() != dtype || om.GetDtype() != dtype ||
		m <= 0 || k <= 0 || n <= 0 || wk != k || om.GetShape()[0] != m || om.GetShape()[1] != n {
		return horizontalMMMember{}, 0, 0, "", false
	}
	if hasBias {
		bm := g.meta(bias)
		if !validMeta(bm, 1) || bm.GetDtype() != dtype || bm.GetShape()[0] != n {
			return horizontalMMMember{}, 0, 0, "", false
		}
	}
	baseSlot, x2dSlot := peelActivation2D(g, lhs, node, m, k, dtype)
	rawWeight, hasRaw := matchTranspose2D(g, rhs, n, k, dtype)
	return horizontalMMMember{
		node: node, baseSlot: baseSlot, x2dSlot: x2dSlot, wSlot: rhs,
		biasSlot: bias, hasBias: hasBias, rawWeight: rawWeight, hasRawWeight: hasRaw, n: n,
	}, m, k, dtype, true
}

func matchUnitAddMM(op *pb.FunctionOp) (uint32, uint32, uint32, bool) {
	a, ok := bindOp(op, "aten.addmm.default", 0, "self", "mat1", "mat2", "beta", "alpha")
	if !ok {
		return 0, 0, 0, false
	}
	b, okB := argSlot(a[0])
	lhs, okL := argSlot(a[1])
	rhs, okR := argSlot(a[2])
	return b, lhs, rhs, okB && okL && okR && isDefaultUnitScale(a[3]) && isDefaultUnitScale(a[4])
}

func isDefaultUnitScale(a *pb.OpArg) bool {
	if a == nil {
		return true
	}
	fv, okF := a.GetKind().(*pb.OpArg_FloatVal)
	return argIntEq(a, 1) || (okF && fv.FloatVal == 1)
}

func peelActivation2D(g *ssaGraph, lhs uint32, at *ssaNode, m, k int64, dtype string) (uint32, uint32) {
	want, cur, best2d := []int64{m, k}, lhs, lhs
	for {
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) {
			return cur, best2d
		}
		src, ok := firstSlotArg(p.op)
		if !ok || !isActivationPeelStep(g, p, src, cur) {
			return cur, best2d
		}
		cur = src
		if metaMatches(g.meta(cur), want, dtype) && g.slots[cur].producer < g.slots[best2d].producer {
			best2d = cur
		}
	}
}

func isActivationPeelStep(g *ssaGraph, n *ssaNode, src, out uint32) bool {
	if !n.pure || n.op.GetUnpackOutputs() != 0 || len(n.inputs) != 1 {
		return false
	}
	switch n.op.GetOp() {
	case "aten._unsafe_view.default", "aten.alias.default", "aten.contiguous.default",
		"aten.detach.default", "aten.flatten.using_ints", "aten.reshape.default",
		"aten.squeeze.default", "aten.squeeze.dim", "aten.squeeze.dims",
		"aten.unflatten.int", "aten.unsqueeze.default", "aten.view.default":
	default:
		return false
	}
	first, ok := firstSlotArg(n.op)
	sm, om := g.meta(src), g.meta(out)
	if !ok || first != src || sm == nil || om == nil || sm.GetDtype() == "" || sm.GetDtype() != om.GetDtype() {
		return false
	}
	na, okA := shapeNumel(sm.GetShape())
	nb, okB := shapeNumel(om.GetShape())
	return okA && okB && na == nb
}

func shapeNumel(shape []int64) (int64, bool) {
	total := int64(1)
	for _, d := range shape {
		if d < 0 || (d > 0 && total > math.MaxInt64/d) {
			return 0, false
		}
		total *= d
	}
	return total, true
}

func findSiblingMMs(g *ssaGraph, baseSlot uint32, seed *ssaNode) []*ssaNode {
	queue, seenSlot, seenMM := []uint32{baseSlot}, map[uint32]bool{baseSlot: true}, map[int]bool{}
	var mms []*ssaNode
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, u := range g.uses(cur) {
			if !g.noBarrierBetween(u, seed) {
				continue
			}
			if u.op.GetOp() == seed.op.GetOp() && u.idx > seed.idx && !seenMM[u.idx] {
				seenMM[u.idx], mms = true, append(mms, u)
			} else if len(u.outputs) == 1 && isActivationPeelStep(g, u, cur, u.outputs[0]) && !seenSlot[u.outputs[0]] {
				seenSlot[u.outputs[0]], queue = true, append(queue, u.outputs[0])
			}
		}
	}
	slices.SortFunc(mms, func(a, b *ssaNode) int { return cmp.Compare(a.idx, b.idx) })
	return mms
}

func matchTranspose2D(g *ssaGraph, wSlot uint32, n, k int64, dtype string) (uint32, bool) {
	for cur := wSlot; ; {
		p := g.producer(cur)
		if p == nil || !p.pure || p.op.GetUnpackOutputs() != 0 || len(p.op.GetKwargs()) != 0 {
			return 0, false
		}
		opName, args := p.op.GetOp(), p.op.GetArgs()
		src, ok := firstSlotArg(p.op)
		if !ok {
			return 0, false
		}
		if (opName == "aten.alias.default" || opName == "aten.detach.default") && len(args) == 1 && sameValidShape(g.meta(src), g.meta(cur), true) {
			cur = src
			continue
		}
		transposed := opName == "aten.t.default" && len(args) == 1
		if opName == "aten.transpose.int" && len(args) == 3 {
			d0, ok0 := argInt(args[1])
			d1, ok1 := argInt(args[2])
			n0, n1 := normDim(d0, 2), normDim(d1, 2)
			transposed = ok0 && ok1 && ((n0 == 0 && n1 == 1) || (n0 == 1 && n1 == 0))
		}
		return src, transposed && metaMatches(g.meta(src), []int64{n, k}, dtype)
	}
}

func derivesFromBoundWeights(g *ssaGraph, wSlot uint32) bool {
	if len(g.boundInputs) == 0 {
		return false
	}
	seen, queue, hasBoundLeaf := map[uint32]bool{wSlot: true}, []uint32{wSlot}, false
	var dagSlots []uint32
	for len(queue) > 0 {
		cur := queue[0]
		queue, dagSlots = queue[1:], append(dagSlots, cur)
		if cur < g.numInputs {
			if g.boundInputs[cur] == 0 {
				return false
			}
			hasBoundLeaf = true
			continue
		}
		p := g.producer(cur)
		if p == nil || !p.pure || !isFoldableWeightOp(p.op) || len(p.inputs) == 0 {
			return false
		}
		for _, in := range p.inputs {
			if !seen[in] {
				seen[in], queue = true, append(queue, in)
			}
		}
	}
	return hasBoundLeaf && !isMutatedPath(g, dagSlots)
}

func isFoldableWeightOp(op *pb.FunctionOp) bool {
	switch op.GetOp() {
	case "aten._unsafe_view.default", "aten.alias.default", "aten.cat.default",
		"aten.clone.default", "aten.contiguous.default", "aten.detach.default",
		"aten.flatten.using_ints", "aten.movedim.int", "aten.narrow.default",
		"aten.permute.default", "aten.reshape.default", "aten.select.int",
		"aten.slice.Tensor", "aten.squeeze.default", "aten.squeeze.dim",
		"aten.squeeze.dims", "aten.stack.default", "aten.t.default",
		"aten.transpose.int", "aten.unflatten.int", "aten.unsqueeze.default",
		"aten.view.default":
		return true
	case "aten.chunk.default", "aten.split.Tensor", "aten.split_with_sizes.default", "aten.unbind.int":
		return op.GetUnpackOutputs() > 0
	case "aten._to_copy.default", "aten.to.dtype", "aten.to.dtype_layout":
		_, ok := parsePureCast(op)
		return ok
	}
	return false
}

func selfSlotArg(op *pb.FunctionOp) (uint32, bool) {
	if len(op.GetArgs()) > 0 {
		if slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return kw.GetName() == "self" }) {
			return 0, false
		}
		return argSlot(op.GetArgs()[0])
	}
	var found uint32
	seen := false
	for _, kw := range op.GetKwargs() {
		if kw.GetName() != "self" {
			continue
		}
		s, ok := argSlot(kw.GetValue())
		if !ok || seen {
			return 0, false
		}
		found, seen = s, true
	}
	return found, seen
}

type whileLoopSubgraphs struct {
	// cond holds the parsed SSA graph for WhileLoopOp.Cond, or nil for a valid zero-op subgraph.
	cond *ssaGraph
	// body holds the parsed SSA graph for WhileLoopOp.Body, or nil for a valid zero-op subgraph.
	body *ssaGraph
	// ok reports whether both subgraphs are structurally valid and analyzable.
	ok bool
}

func isMutatedPath(g *ssaGraph, roots []uint32) bool {
	return isMutatedPathAtDepth(g, roots, 0, false)
}

func isMutatedPathAtDepth(g *ssaGraph, roots []uint32, depth int, forbidOutputs bool) bool {
	seen, queue := make(map[uint32]bool, len(roots)*2), make([]uint32, 0, len(roots)*2)
	push := func(s uint32) {
		if !seen[s] {
			seen[s], queue = true, append(queue, s)
		}
	}
	for _, s := range roots {
		push(s)
	}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		if forbidOutputs && g.isGraphOutput(cur) {
			return true
		}
		if p := g.producer(cur); p != nil {
			if !p.pure {
				return true
			}
			if isMayAliasOp(p.op) {
				src, ok := selfSlotArg(p.op)
				if !ok {
					return true
				}
				push(src)
			}
		}
		for _, u := range g.uses(cur) {
			if !u.pure {
				if u.op.GetWhileLoop() == nil || whileLoopMutatesSlot(g, u, cur, depth) {
					return true
				}
				continue
			}
			if !isMayAliasOp(u.op) {
				continue
			}
			src, ok := selfSlotArg(u.op)
			if !ok {
				return true
			}
			if src == cur {
				for _, out := range u.outputs {
					push(out)
				}
			}
		}
		if h := g.boundInputs[cur]; h != 0 {
			for s, bh := range g.boundInputs {
				if bh == h {
					push(s)
				}
			}
		}
	}
	return false
}

func whileLoopMutatesSlot(g *ssaGraph, u *ssaNode, slot uint32, depth int) bool {
	wl := u.op.GetWhileLoop()
	if wl == nil || depth >= maxSubgraphDepth || slices.Contains(wl.GetCarriedSlots(), slot) {
		return true
	}
	nCarried := len(wl.GetCarriedSlots())
	var invRoots []uint32
	for j, inv := range wl.GetInvariantSlots() {
		if inv == slot {
			invRoots = append(invRoots, uint32(nCarried+j))
		}
	}
	subs := whileLoopGraphsFor(g, u)
	if len(invRoots) == 0 || !subs.ok {
		return true
	}
	if subs.cond != nil && isMutatedPathAtDepth(subs.cond, invRoots, depth+1, false) {
		return true
	}
	if subs.body == nil {
		return slices.ContainsFunc(wl.GetBody().GetOutputSlots(), func(out uint32) bool { return slices.Contains(invRoots, out) })
	}
	return isMutatedPathAtDepth(subs.body, invRoots, depth+1, true)
}

func whileLoopGraphsFor(g *ssaGraph, node *ssaNode) whileLoopSubgraphs {
	if entry, ok := g.whileLoopGraphs[node.idx]; ok {
		return entry
	}
	wl := node.op.GetWhileLoop()
	nCarried := len(wl.GetCarriedSlots())
	expected := int64(nCarried) + int64(len(wl.GetInvariantSlots()))
	var entry whileLoopSubgraphs
	if wl != nil && wl.GetSpeculation() == nil && nCarried > 0 && expected <= math.MaxUint32 {
		condG, okC := buildSubgraphSSA(wl.GetCond(), uint32(expected), 1, g.req.GetProvenance())
		bodyG, okB := buildSubgraphSSA(wl.GetBody(), uint32(expected), nCarried, g.req.GetProvenance())
		if okC && okB {
			entry = whileLoopSubgraphs{cond: condG, body: bodyG, ok: true}
		}
	}
	if g.whileLoopGraphs == nil {
		g.whileLoopGraphs = make(map[int]whileLoopSubgraphs)
	}
	g.whileLoopGraphs[node.idx] = entry
	return entry
}

func buildSubgraphSSA(sub *pb.FunctionSubgraph, expectedInputs uint32, expectedOutputs int, prov *pb.FunctionProvenance) (*ssaGraph, bool) {
	if sub == nil || sub.GetNumInputs() != expectedInputs || len(sub.GetOutputSlots()) != expectedOutputs {
		return nil, false
	}
	if len(sub.GetOps()) == 0 {
		return nil, len(sub.GetSlotMeta()) == int(expectedInputs) &&
			!slices.ContainsFunc(sub.GetOutputSlots(), func(s uint32) bool { return s >= expectedInputs })
	}
	return newSSAGraph(&pb.DefineFunctionRequest{
		NumInputs: sub.GetNumInputs(), Ops: sub.GetOps(),
		OutputSlots: sub.GetOutputSlots(), SlotMeta: sub.GetSlotMeta(), Provenance: prov,
	})
}

// sharedSplitOutputSafe checks that an M == 1 dim-1 split view (contiguous,
// without aten.contiguous.default, but sharing storage with sibling slices)
// does not escape via OutputSlots, feed as_strided/_reshape_alias, or undergo
// in-place mutation.
func sharedSplitOutputSafe(g *ssaGraph, outSlot uint32) bool {
	aliases, queue := map[uint32]bool{outSlot: true}, []uint32{outSlot}
	var kvMutators []*ssaNode
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		if g.isGraphOutput(cur) {
			return false
		}
		for _, u := range g.uses(cur) {
			if !u.pure {
				if !kvStateMutatorOps[u.op.GetOp()] || slices.ContainsFunc(u.op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return kw.GetName() == "out" }) {
					return false
				}
				kvMutators = append(kvMutators, u)
				continue
			}
			if !isMayAliasOp(u.op) {
				continue
			}
			src, ok := selfSlotArg(u.op)
			if !ok || (src == cur && (u.op.GetOp() == "aten.as_strided.default" || u.op.GetOp() == "aten._reshape_alias.default")) {
				return false
			}
			if src == cur {
				for _, out := range u.outputs {
					if !aliases[out] {
						aliases[out], queue = true, append(queue, out)
					}
				}
			}
		}
	}
	return !slices.ContainsFunc(kvMutators, func(u *ssaNode) bool {
		dst, ok := selfSlotArg(u.op)
		return !ok || aliases[dst]
	})
}

func pickHorizontalMMAnchor(g *ssaGraph, x2d uint32, group []horizontalMMMember, useT bool) (*ssaNode, bool) {
	minAnchor, maxAnchor := g.slots[x2d].producer+1, group[len(group)-1].node.idx
	for _, mem := range group {
		wIn := mem.wSlot
		if useT {
			wIn = mem.rawWeight
		}
		minAnchor = max(minAnchor, g.slots[wIn].producer+1)
		if mem.hasBias {
			minAnchor = max(minAnchor, g.slots[mem.biasSlot].producer+1)
		}
		for _, u := range g.uses(mem.node.outputs[0]) {
			maxAnchor = min(maxAnchor, u.idx)
		}
	}
	idx := max(group[0].node.idx, minAnchor)
	if idx > maxAnchor || !g.noBarrierBetween(&g.nodes[idx], group[0].node) {
		return nil, false
	}
	return &g.nodes[idx], true
}
