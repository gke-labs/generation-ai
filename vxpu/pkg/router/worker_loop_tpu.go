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

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	whileLoopFixedScanRuleName      = "while_loop_fixed_scan"
	whileLoopFixedSubgraphsRuleName = "while_loop_fixed_subgraphs"
	whileLoopSubgraphsRuleName      = "while_loop_subgraphs"
)

type intDtypeSpec struct {
	// canon is the canonical PyTorch integer dtype name.
	canon string
	// min is the minimum representable value of this integer dtype.
	min int64
	// max is the maximum representable value of this integer dtype.
	max int64
}

var scalarIntDtypes = map[string]intDtypeSpec{
	"int64": {"int64", math.MinInt64, math.MaxInt64}, "long": {"int64", math.MinInt64, math.MaxInt64},
	"int32": {"int32", math.MinInt32, math.MaxInt32}, "int": {"int32", math.MinInt32, math.MaxInt32},
	"int16": {"int16", math.MinInt16, math.MaxInt16}, "short": {"int16", math.MinInt16, math.MaxInt16},
	"int8": {"int8", math.MinInt8, math.MaxInt8}, "uint8": {"uint8", 0, math.MaxUint8},
}

// lowerWhileLoopsForDevice assigns an explicit WhileLoopLowering to eligible
// UNSPECIFIED WhileLoopOp nodes for TPU and CUDA targets. On TPU, it selects
// SCAN with a proven fixed_iterations count for constant-bound counter loops
// (and trivially true loops bounded by max_iterations) and selects SUBGRAPHS
// otherwise, except inside an explicit NATIVE or SCAN outer loop where
// SUBGRAPHS is invalid. On CUDA, it selects SUBGRAPHS with a proven
// fixed_iterations count outside explicit NATIVE or SCAN outer loops so
// TensorWorker skips per-step cond evaluation and device-to-host syncs, while
// leaving dynamic and early-exit loops untouched.
func lowerWhileLoopsForDevice(req *pb.DefineFunctionRequest, device string) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo) {
	normDev := kernelplan.NormalizeDeviceType(device)
	if normDev != "tpu" && normDev != "cuda" {
		return req, nil
	}
	if req == nil || len(req.GetOps()) == 0 || slices.Contains(req.GetBoundInputHandles(), 0) {
		return req, nil
	}
	provCount, ok := validateProvenanceTable(req.GetProvenance())
	if !ok {
		return req, nil
	}
	out := proto.CloneOf(req)
	slotBudget := int64(maxLoopDonationSlots)
	root, ok := buildLoopGraph(int64(out.GetNumInputs())+int64(len(out.GetBoundInputHandles())), out.GetOps(), out.GetOutputSlots(), out.GetSlotMeta(), provCount, 0, &slotBudget)
	if !ok {
		return req, nil
	}
	var scanCount, fixedSubgraphsCount, subgraphsCount int
	if normDev == "tpu" {
		scanCount, subgraphsCount, _ = applyTPUWhileLoops(root, false)
	} else {
		fixedSubgraphsCount = applyCUDAWhileLoops(root, false)
	}
	if scanCount == 0 && fixedSubgraphsCount == 0 && subgraphsCount == 0 {
		return req, nil
	}
	var summary []*pb.FunctionRewriteRuleInfo
	if scanCount > 0 {
		summary = append(summary, &pb.FunctionRewriteRuleInfo{Rule: whileLoopFixedScanRuleName, AppliedCount: uint32(scanCount)})
	}
	if fixedSubgraphsCount > 0 {
		summary = append(summary, &pb.FunctionRewriteRuleInfo{Rule: whileLoopFixedSubgraphsRuleName, AppliedCount: uint32(fixedSubgraphsCount)})
	}
	if subgraphsCount > 0 {
		summary = append(summary, &pb.FunctionRewriteRuleInfo{Rule: whileLoopSubgraphsRuleName, AppliedCount: uint32(subgraphsCount)})
	}
	return out, summary
}

func applyCUDAWhileLoops(g *loopGraph, insideWholeGraph bool) int {
	fixedSubgraphsCount := 0
	for i := range g.ops {
		wl := g.ops[i].op.GetWhileLoop()
		if wl == nil {
			continue
		}
		lw := wl.GetLowering()
		childWhole := insideWholeGraph || lw == pb.WhileLoopLowering_WHILE_LOOP_LOWERING_NATIVE || lw == pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SCAN
		fixedSubgraphsCount += applyCUDAWhileLoops(g.ops[i].cond, childWhole)
		fixedSubgraphsCount += applyCUDAWhileLoops(g.ops[i].body, childWhole)
		if lw != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_UNSPECIFIED || insideWholeGraph {
			continue
		}
		if iters, ok := detectFixedWhileLoopIterations(g, i); ok {
			wl.Lowering, wl.FixedIterations = pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS, iters
			fixedSubgraphsCount++
		}
	}
	return fixedSubgraphsCount
}

func applyTPUWhileLoops(g *loopGraph, insideWholeGraph bool) (scanCount, subgraphsCount int, hasSubgraphs bool) {
	for i := range g.ops {
		wl := g.ops[i].op.GetWhileLoop()
		if wl == nil {
			continue
		}
		lw := wl.GetLowering()
		childWhole := insideWholeGraph || lw == pb.WhileLoopLowering_WHILE_LOOP_LOWERING_NATIVE || lw == pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SCAN
		cScan, cSub, cHasSub := applyTPUWhileLoops(g.ops[i].cond, childWhole)
		bScan, bSub, bHasSub := applyTPUWhileLoops(g.ops[i].body, childWhole)
		scanCount, subgraphsCount = scanCount+cScan+bScan, subgraphsCount+cSub+bSub
		nestedHasSub := cHasSub || bHasSub
		if lw != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_UNSPECIFIED {
			hasSubgraphs = hasSubgraphs || nestedHasSub || lw == pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS
		} else if iters, ok := detectFixedWhileLoopIterations(g, i); !nestedHasSub && !hasHostOffloadOp(g.ops[i].cond) && !hasHostOffloadOp(g.ops[i].body) && ok {
			wl.Lowering, wl.FixedIterations = pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SCAN, iters
			scanCount++
		} else if !insideWholeGraph {
			wl.Lowering, wl.FixedIterations = pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS, 0
			subgraphsCount++
			hasSubgraphs = true
		}
	}
	return scanCount, subgraphsCount, hasSubgraphs
}

func detectFixedWhileLoopIterations(outer *loopGraph, loopIdx int) (uint32, bool) {
	info := &outer.ops[loopIdx]
	wl := info.op.GetWhileLoop()
	if slices.ContainsFunc(info.cond.ops, func(o loopOpInfo) bool { return !isPureOp(o.op) }) {
		return 0, false
	}
	if wl.GetMaxIterations() > 0 {
		if v, _, ok := resolveLoopScalarConst(outer, loopIdx, info.cond, info.cond.outputSlots[0], -1, true); ok && v == 1 {
			return wl.GetMaxIterations(), true
		}
	}
	counterIdx, limit, inclusive, ok := matchCondCounterBound(outer, loopIdx, info.cond)
	if !ok {
		return 0, false
	}
	start, dtSpec, storageRoot, ok := parseScalarConst(outer, wl.GetCarriedSlots()[counterIdx], loopIdx, false)
	if !ok || start < 0 {
		return 0, false
	}
	if aliases, ok := unmutatedAliases(outer, storageRoot, loopIdx); !ok ||
		hasAliasedSlot(aliases, wl.GetInvariantSlots(), -1) || hasAliasedSlot(aliases, wl.GetCarriedSlots(), counterIdx) {
		return 0, false
	}
	if !bodyIncrementsCounterByOne(outer, loopIdx, info.body, counterIdx, dtSpec.canon) || limit < start || (!inclusive && limit == start) {
		return 0, false
	}
	raw := uint64(limit - start)
	if inclusive {
		raw++
	}
	if m := uint64(wl.GetMaxIterations()); m > 0 && m < raw {
		raw = m
	}
	if raw == 0 || raw > math.MaxUint32 || raw > uint64(dtSpec.max-start) {
		return 0, false
	}
	return uint32(raw), true
}

func matchCondCounterBound(outer *loopGraph, loopIdx int, cond *loopGraph) (int, int64, bool, bool) {
	nCarried := uint32(len(outer.ops[loopIdx].op.GetWhileLoop().GetCarriedSlots()))
	outSlot, _, ok := peelLoopCopy(cond, cond.outputSlots[0], -1)
	if !ok || cond.slots[outSlot].producer < 0 {
		return 0, 0, false, false
	}
	prodIdx := cond.slots[outSlot].producer
	op := cond.ops[prodIdx].op
	args, ok := bindOp(op, op.GetOp(), 0, "self", "other")
	if !ok || args[0] == nil || args[1] == nil {
		return 0, 0, false, false
	}
	switch op.GetOp() {
	case "aten.lt.Scalar", "aten.le.Scalar":
		s, okS := argSlot(args[0])
		lim, okL := argInt(args[1])
		if !okS || !okL {
			return 0, 0, false, false
		}
		k, _, okK := peelLoopCopy(cond, s, prodIdx)
		return int(k), lim, op.GetOp() == "aten.le.Scalar", okK && k < nCarried
	case "aten.lt.Tensor", "aten.le.Tensor", "aten.gt.Tensor", "aten.ge.Tensor":
		cArg, lArg := args[0], args[1]
		if op.GetOp() == "aten.gt.Tensor" || op.GetOp() == "aten.ge.Tensor" {
			cArg, lArg = args[1], args[0]
		}
		cs, okCS := argSlot(cArg)
		if !okCS {
			return 0, 0, false, false
		}
		k, _, okK := peelLoopCopy(cond, cs, prodIdx)
		if !okK || k >= nCarried {
			return 0, 0, false, false
		}
		inclusive := op.GetOp() == "aten.le.Tensor" || op.GetOp() == "aten.ge.Tensor"
		if lim, okL := argInt(lArg); okL {
			return int(k), lim, inclusive, true
		}
		ls, okLS := argSlot(lArg)
		if !okLS {
			return 0, 0, false, false
		}
		lim, _, okL := resolveLoopScalarConst(outer, loopIdx, cond, ls, prodIdx, false)
		return int(k), lim, inclusive, okL
	}
	return 0, 0, false, false
}

func bodyIncrementsCounterByOne(outer *loopGraph, loopIdx int, body *loopGraph, counterIdx int, counterDtype string) bool {
	outSlot := body.outputSlots[counterIdx]
	if _, ok := unmutatedAliases(body, uint32(counterIdx), -1); !ok {
		return false
	}
	if m := body.meta(outSlot); m != nil && m.GetDtype() != "" && (len(m.GetShape()) != 0 || scalarIntDtypes[m.GetDtype()].canon != counterDtype) {
		return false
	}
	peeledOut, outRoot, ok := peelLoopCopy(body, outSlot, -1)
	if !ok || body.slots[peeledOut].producer < 0 {
		return false
	}
	if outAliases, ok := unmutatedAliases(body, outRoot, -1); !ok || hasAliasedSlot(outAliases, body.outputSlots, counterIdx) {
		return false
	}
	prodIdx := body.slots[peeledOut].producer
	op := body.ops[prodIdx].op
	args, ok := bindOp(op, op.GetOp(), 0, "self", "other", "alpha")
	if !ok || args[0] == nil || args[1] == nil || (!isNoneArg(args[2]) && !argIntEq(args[2], 1)) {
		return false
	}
	isCounter := func(a *pb.OpArg) bool {
		s, ok := argSlot(a)
		if !ok {
			return false
		}
		p, _, ok := peelLoopCopy(body, s, prodIdx)
		return ok && int(p) == counterIdx
	}
	if op.GetOp() == "aten.add.Scalar" {
		return isCounter(args[0]) && argIntEq(args[1], 1)
	}
	if op.GetOp() != "aten.add.Tensor" {
		return false
	}
	for i := range 2 {
		if isCounter(args[i]) {
			if argIntEq(args[1-i], 1) {
				return true
			}
			if otherSlot, ok := argSlot(args[1-i]); ok {
				v, spec, ok := resolveLoopScalarConst(outer, loopIdx, body, otherSlot, prodIdx, false)
				return ok && v == 1 && spec.canon == counterDtype
			}
		}
	}
	return false
}

// resolveLoopScalarConst resolves a constant scalar produced in sub or carried
// as a loop invariant, verifying invariant non-mutation and non-aliasing into
// body outputs.
func resolveLoopScalarConst(outer *loopGraph, loopIdx int, sub *loopGraph, slot uint32, stopIdx int, wantTrue bool) (int64, intDtypeSpec, bool) {
	peeled, _, ok := peelLoopCopy(sub, slot, stopIdx)
	if !ok {
		return 0, intDtypeSpec{}, false
	}
	if sub.slots[peeled].producer >= 0 {
		v, spec, _, ok := parseScalarConst(sub, slot, stopIdx, wantTrue)
		return v, spec, ok
	}
	wl := outer.ops[loopIdx].op.GetWhileLoop()
	nCarried := uint32(len(wl.GetCarriedSlots()))
	if peeled < nCarried || int(peeled-nCarried) >= len(wl.GetInvariantSlots()) {
		return 0, intDtypeSpec{}, false
	}
	v, spec, storageRoot, ok := parseScalarConst(outer, wl.GetInvariantSlots()[int(peeled-nCarried)], loopIdx, wantTrue)
	if !ok {
		return 0, intDtypeSpec{}, false
	}
	outerAliases, ok := unmutatedAliases(outer, storageRoot, loopIdx)
	if !ok || hasAliasedSlot(outerAliases, wl.GetCarriedSlots(), -1) {
		return 0, intDtypeSpec{}, false
	}
	body := outer.ops[loopIdx].body
	for m, inv := range wl.GetInvariantSlots() {
		if outerAliases[inv] {
			if bodyAliases, ok := unmutatedAliases(body, nCarried+uint32(m), -1); !ok || hasAliasedSlot(bodyAliases, body.outputSlots, -1) {
				return 0, intDtypeSpec{}, false
			}
		}
	}
	return v, spec, true
}

func parseScalarConst(g *loopGraph, slot uint32, stopIdx int, wantTrue bool) (int64, intDtypeSpec, uint32, bool) {
	peeled, storageRoot, ok := peelLoopCopy(g, slot, stopIdx)
	if !ok || g.slots[peeled].producer < 0 {
		return 0, intDtypeSpec{}, 0, false
	}
	op := g.ops[g.slots[peeled].producer].op
	var fillArg, dtArg *pb.OpArg
	implicitOne, fullDefault := false, false
	emptySeq := func(a *pb.OpArg) bool {
		sv, ok := a.GetKind().(*pb.OpArg_SequenceVal)
		return ok && len(sv.SequenceVal.GetItems()) == 0
	}
	switch op.GetOp() {
	case "aten.zeros.default", "aten.ones.default":
		args, ok := bindOp(op, op.GetOp(), 0, "size", "dtype", "layout", "device", "pin_memory")
		if !ok || !emptySeq(args[0]) {
			return 0, intDtypeSpec{}, 0, false
		}
		dtArg, implicitOne = args[1], op.GetOp() == "aten.ones.default"
	case "aten.full.default":
		args, ok := bindOp(op, op.GetOp(), 0, "size", "fill_value", "dtype", "layout", "device", "pin_memory")
		if !ok || !emptySeq(args[0]) {
			return 0, intDtypeSpec{}, 0, false
		}
		fillArg, dtArg, fullDefault = args[1], args[2], true
	case "aten.scalar_tensor.default":
		args, ok := bindOp(op, op.GetOp(), 0, "s", "dtype", "layout", "device", "pin_memory")
		if !ok {
			return 0, intDtypeSpec{}, 0, false
		}
		fillArg, dtArg = args[0], args[1]
	default:
		return 0, intDtypeSpec{}, 0, false
	}
	dtName := ""
	if !isNoneArg(dtArg) {
		d, ok := dtArg.GetKind().(*pb.OpArg_DtypeVal)
		if !ok {
			return 0, intDtypeSpec{}, 0, false
		}
		dtName = d.DtypeVal
	}
	m := g.meta(slot)
	if wantTrue {
		b := implicitOne
		if fillArg != nil {
			b, ok = argBool(fillArg)
		}
		valid := ok && b && (dtName == "bool" || (dtName == "" && fullDefault && isKind[*pb.OpArg_BoolVal](fillArg))) &&
			(m == nil || m.GetDtype() == "" || (len(m.GetShape()) == 0 && m.GetDtype() == "bool"))
		return 1, intDtypeSpec{}, storageRoot, valid
	}
	if dtName == "" && fullDefault {
		dtName = "int64"
	}
	spec, ok := scalarIntDtypes[dtName]
	if !ok {
		return 0, intDtypeSpec{}, 0, false
	}
	var v int64
	if fillArg != nil {
		if v, ok = argInt(fillArg); !ok {
			return 0, intDtypeSpec{}, 0, false
		}
	} else if implicitOne {
		v = 1
	}
	valid := v >= spec.min && v <= spec.max &&
		(m == nil || m.GetDtype() == "" || (len(m.GetShape()) == 0 && scalarIntDtypes[m.GetDtype()].canon == spec.canon))
	return v, spec, storageRoot, valid
}

func hasAliasedSlot(aliases map[uint32]bool, slots []uint32, skipIdx int) bool {
	for i, s := range slots {
		if i != skipIdx && aliases[s] {
			return true
		}
	}
	return false
}

func peelLoopCopy(g *loopGraph, slot uint32, stopIdx int) (uint32, uint32, bool) {
	cur, storageRoot, curStop, hitClone := slot, slot, stopIdx, false
	for range maxFusionArgDepth {
		if _, ok := unmutatedAliases(g, cur, curStop); !ok {
			return 0, 0, false
		}
		prodIdx := g.slots[cur].producer
		if prodIdx < 0 {
			return cur, storageRoot, true
		}
		op := g.ops[prodIdx].op
		if !isPureOp(op) || op.GetUnpackOutputs() != 0 ||
			(op.GetOp() != "aten.alias.default" && op.GetOp() != "aten.detach.default" && op.GetOp() != "aten.clone.default") {
			return cur, storageRoot, true
		}
		src, ok := opSlot(op, 0, "self")
		if !ok {
			return 0, 0, false
		}
		if op.GetOp() == "aten.clone.default" {
			hitClone, curStop = true, prodIdx
		} else if !hitClone {
			storageRoot = src
		}
		cur = src
	}
	return 0, 0, false
}

func unmutatedAliases(g *loopGraph, root uint32, stopIdx int) (map[uint32]bool, bool) {
	return g.collectAliases(root, nil, func(useIdx int, s uint32, op *pb.FunctionOp) (bool, bool) {
		if stopIdx >= 0 && useIdx >= stopIdx {
			return false, true
		}
		if isPureOp(op) {
			return true, true
		}
		if op == nil || op.GetWhileLoop() != nil ||
			slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return kw.GetName() == "out" }) {
			return false, false
		}
		switch op.GetOp() {
		case "aten.copy_.default", "aten.index_copy_.default", "aten.index_put_.default",
			"aten.scatter_.src", "aten.scatter_.value":
			selfSlot, ok := opSlot(op, 0, "self")
			return false, ok && selfSlot != s
		}
		return false, false
	})
}
