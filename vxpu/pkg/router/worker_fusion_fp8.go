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

// Block-scaled FP8 SSA rewrite rules for DefineFunctionRequest:
//  1. vxpu.fp8_block_linear.default: float8_e4m3fn block dequant feeding
//     aten.linear, aten.mm, or aten.addmm (optional transpose and same-dtype 1D bias).
//  2. vxpu.fp8_block_indexed_matvec.default: dim-0 indexed 3D [E, N, K]
//     float8_e4m3fn expert banks feeding aten.bmm (optional trailing 2D squeeze).
//  3. vxpu.fp8_block_grouped_mm.default: 3D float8_e4m3fn expert banks feeding
//     aten._grouped_mm with int32 offs for transposed forward and un-transposed backward.
const (
	fp8BlockLinearRuleName         = "fp8_block_linear"
	fp8BlockLinearCatalogOp        = "vxpu::fp8_block_linear"
	fp8BlockLinearWorkerOp         = "vxpu.fp8_block_linear.default"
	fp8BlockIndexedMatvecRuleName  = "fp8_block_indexed_matvec"
	fp8BlockIndexedMatvecCatalogOp = "vxpu::fp8_block_indexed_matvec"
	fp8BlockIndexedMatvecWorkerOp  = "vxpu.fp8_block_indexed_matvec.default"
	fp8BlockGroupedMMRuleName      = "fp8_block_grouped_mm"
	fp8BlockGroupedMMCatalogOp     = "vxpu::fp8_block_grouped_mm"
	fp8BlockGroupedMMWorkerOp      = "vxpu.fp8_block_grouped_mm.default"
	fp8WeightDtype                 = "float8_e4m3fn"
	fp8ScaleDtype                  = "float32"
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:      fp8BlockLinearRuleName,
		catalogOp: fp8BlockLinearCatalogOp,
		opNames:   []string{"aten.linear.default", "aten.mm.default", "aten.addmm.default"},
		pureOps:   []string{fp8BlockLinearWorkerOp},
		match:     matchFP8BlockLinear,
	})
	registerRewriteRule(ssaRewriteRule{
		name:      fp8BlockIndexedMatvecRuleName,
		catalogOp: fp8BlockIndexedMatvecCatalogOp,
		opNames:   []string{"aten.bmm.default"},
		pureOps:   []string{fp8BlockIndexedMatvecWorkerOp},
		match:     matchFP8BlockIndexedMatvec,
	})
	registerRewriteRule(ssaRewriteRule{
		name:      fp8BlockGroupedMMRuleName,
		catalogOp: fp8BlockGroupedMMCatalogOp,
		opNames:   []string{"aten._grouped_mm.default"},
		pureOps:   []string{fp8BlockGroupedMMWorkerOp},
		match:     matchFP8BlockGroupedMM,
	})
}

type fp8CastMode uint8

const (
	fp8CastNone fp8CastMode = iota
	fp8CastFloat
	fp8CastWeight
	fp8CastWideInt
)

var intBitWidth = map[string]int{"int8": 8, "uint8": 8, "int16": 16, "int32": 32, "int64": 64}

type fp8DequantMatch struct {
	// weightSlot is the float8_e4m3fn weight tensor slot before dequantization.
	weightSlot uint32
	// scaleSlot is the float32 block scale tensor slot before broadcasting.
	scaleSlot uint32
	// block0 is the block size along the weight tensor's second-to-last dimension.
	block0 int64
	// block1 is the block size along the weight tensor's last dimension.
	block1 int64
	// matched holds all intermediate SSA nodes examined by the dequantization match.
	matched []*ssaNode
}

func matchFP8BlockLinear(g *ssaGraph, node *ssaNode) *ssaRewrite {
	xSlot, wSlot, biasSlot, hasBias, needT, ok := parseLinearAnchor(node.op)
	if !ok {
		return nil
	}
	xs, xd := g.meta(xSlot).GetShape(), g.meta(xSlot).GetDtype()
	if !fusedAddRMSNormDtypes[xd] || len(xs) == 0 || (needT && len(xs) != 2) ||
		slices.ContainsFunc(xs, isNeg) || xs[len(xs)-1] <= 0 || g.meta(wSlot).GetDtype() != xd {
		return nil
	}
	matched := []*ssaNode{node}
	if needT {
		var tNodes []*ssaNode
		if wSlot, tNodes, ok = peelTransposeLast2(g, wSlot, node, 2); !ok {
			return nil
		}
		matched = append(matched, tNodes...)
	}
	deq := matchFP8Dequant(g, wSlot, node, 2, g.meta(wSlot).GetDtype())
	if deq == nil {
		return nil
	}
	ws := g.meta(deq.weightSlot).GetShape()
	n := ws[0]
	if n <= 0 || ws[1] != xs[len(xs)-1] || !metaMatches(g.meta(node.outputs[0]), append(slices.Clone(xs[:len(xs)-1]), n), xd) {
		return nil
	}
	biasArg := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
	if hasBias {
		if !metaMatches(g.meta(biasSlot), []int64{n}, xd) {
			return nil
		}
		biasArg = opSlotArg(biasSlot)
	}
	return emitFP8(g, node, node.outputs[0], append(matched, deq.matched...), fp8BlockLinearWorkerOp,
		[]*pb.OpArg{opSlotArg(xSlot), opSlotArg(deq.weightSlot), opSlotArg(deq.scaleSlot), biasArg, intOpArg(deq.block0), intOpArg(deq.block1)},
		g.meta(node.outputs[0]))
}

func parseLinearAnchor(op *pb.FunctionOp) (x, w, bias uint32, hasBias, needT, ok bool) {
	switch op.GetOp() {
	case "aten.linear.default":
		if a, okA := bindOp(op, "aten.linear.default", 0, "input", "weight", "bias"); okA {
			x, okX := argSlot(a[0])
			w, okW := argSlot(a[1])
			if okX && okW && isNoneArg(a[2]) {
				return x, w, 0, false, false, true
			}
			b, okB := argSlot(a[2])
			return x, w, b, okB, false, okX && okW && okB
		}
	case "aten.mm.default":
		x, w, okM := matchBinaryOp(op, "aten.mm.default")
		return x, w, 0, false, true, okM
	case "aten.addmm.default":
		if a, okA := bindOp(op, "aten.addmm.default", 0, "self", "mat1", "mat2", "beta", "alpha"); okA {
			b, okB := argSlot(a[0])
			x, okX := argSlot(a[1])
			w, okW := argSlot(a[2])
			return x, w, b, true, true, okB && okX && okW && (a[3] == nil || argIsOne(a[3])) && (a[4] == nil || argIsOne(a[4]))
		}
	}
	return 0, 0, 0, false, false, false
}

func matchFP8BlockIndexedMatvec(g *ssaGraph, bmm *ssaNode) *ssaRewrite {
	lhs, rhs, okBMM := matchBinaryOp(bmm.op, "aten.bmm.default")
	lm, rm, om := g.meta(lhs), g.meta(rhs), g.meta(bmm.outputs[0])
	xd, ls, rs := lm.GetDtype(), lm.GetShape(), rm.GetShape()
	if !okBMM || !validMeta(lm, 3) || !validMeta(rm, 3) || !validMeta(om, 3) || !fusedAddRMSNormDtypes[xd] ||
		rm.GetDtype() != xd || om.GetDtype() != xd || rs[0] != ls[0] || ls[2] != rs[1] || !slices.Equal(om.GetShape(), []int64{ls[0], ls[1], rs[2]}) {
		return nil
	}
	if rs[2] == 1 {
		if w, s, idx, bn, bk, nodes, okW := matchIndexedFP8Weight(g, lhs, bmm, false); okW {
			return emitIndexedMatvec(g, bmm, rhs, 2, ls[0], ls[1], ls[2], xd, om, w, s, idx, bn, bk, nodes)
		}
	}
	if ls[1] == 1 {
		if w, s, idx, bn, bk, nodes, okW := matchIndexedFP8Weight(g, rhs, bmm, true); okW {
			return emitIndexedMatvec(g, bmm, lhs, 1, ls[0], rs[2], ls[2], xd, om, w, s, idx, bn, bk, nodes)
		}
	}
	return nil
}

func emitIndexedMatvec(g *ssaGraph, bmm *ssaNode, x3d uint32, sqDim int, m, n, k int64, xd string, om *pb.SlotMeta, w, s, idx uint32, bn, bk int64, wNodes []*ssaNode) *ssaRewrite {
	ws, idxM := g.meta(w).GetShape(), g.meta(idx)
	if n <= 0 || k <= 0 || ws[0] <= 0 || ws[1] != n || ws[2] != k || !validMeta(idxM, 1) || idxM.GetShape()[0] != m || intBitWidth[idxM.GetDtype()] == 0 {
		return nil
	}
	matched := []*ssaNode{bmm}
	sqNode := matchSoleSqueeze2D(g, bmm, sqDim, m, n, xd)
	if sqNode != nil {
		matched = append(matched, sqNode)
	}
	matched = append(matched, wNodes...)
	x2d, lifted := x3d, false
	xCur, xPre := stripSameShape(g, x3d, bmm, fp8CastNone)
	if xp := pureProd(g, xCur, bmm); xp != nil && validMeta(g.meta(xCur), 3) && g.meta(xCur).GetShape()[sqDim] == 1 {
		if src, ok := matchSingletonInsert(g, xp, xCur); ok && metaMatches(g.meta(src), []int64{m, k}, xd) {
			x2d, lifted, matched = src, true, slices.Concat(matched, xPre, []*ssaNode{xp})
		}
	}
	prov := firstProvenance(matched...)
	rw := g.newRewrite(bmm, matched...)
	if !lifted {
		x2d = rw.emit(&pb.FunctionOp{Op: "aten.squeeze.dim", Args: []*pb.OpArg{opSlotArg(x3d), intOpArg(int64(sqDim))}, ProvenanceId: prov}, &pb.SlotMeta{Shape: []int64{m, k}, Dtype: xd})[0]
	}
	mv := rw.emit(&pb.FunctionOp{
		Op: fp8BlockIndexedMatvecWorkerOp, Args: []*pb.OpArg{opSlotArg(x2d), opSlotArg(w), opSlotArg(s), opSlotArg(idx), intOpArg(bn), intOpArg(bk)}, ProvenanceId: prov,
	}, &pb.SlotMeta{Shape: []int64{m, n}, Dtype: xd})[0]
	if sqNode != nil {
		rw.replaceSlot(sqNode.outputs[0], mv)
		return rw
	}
	rw.replaceSlot(bmm.outputs[0], rw.emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(mv), intOpArg(int64(sqDim))}, ProvenanceId: prov}, om)[0])
	return rw
}

func matchFP8BlockGroupedMM(g *ssaGraph, node *ssaNode) *ssaRewrite {
	a, ok := bindOp(node.op, "aten._grouped_mm.default", 0, "self", "mat2", "offs", "bias", "out_dtype")
	if !ok || !isNoneArg(a[3]) {
		return nil
	}
	xSlot, okX := argSlot(a[0])
	mat2Slot, okW := argSlot(a[1])
	offsSlot, okO := argSlot(a[2])
	xm, mm, fm, om := g.meta(xSlot), g.meta(mat2Slot), g.meta(offsSlot), g.meta(node.outputs[0])
	xd := xm.GetDtype()
	if !okX || !okW || !okO || !validMeta(xm, 2) || !validMeta(mm, 3) || !validMeta(fm, 1) || !validMeta(om, 2) ||
		!fusedAddRMSNormDtypes[xd] || mm.GetDtype() != xd || fm.GetDtype() != "int32" || om.GetDtype() != xd {
		return nil
	}
	if dt, okDT := a[4].GetKind().(*pb.OpArg_DtypeVal); !isNoneArg(a[4]) && (!okDT || dt.DtypeVal != xd) {
		return nil
	}
	m, k, e, mk, n := xm.GetShape()[0], xm.GetShape()[1], mm.GetShape()[0], mm.GetShape()[1], mm.GetShape()[2]
	if e <= 0 || k <= 0 || n <= 0 || mk != k || fm.GetShape()[0] != e || !slices.Equal(om.GetShape(), []int64{m, n}) {
		return nil
	}
	var deq *fp8DequantMatch
	var transposeB bool
	var bn, bk int64
	matched := []*ssaNode{node}
	if wSlot, tNodes, okT := peelTransposeLast2(g, mat2Slot, node, 3); okT {
		if d := matchFP8Dequant(g, wSlot, node, 3, g.meta(wSlot).GetDtype()); d != nil {
			deq, transposeB, bn, bk, matched = d, true, d.block0, d.block1, append(matched, tNodes...)
		}
	}
	if deq == nil {
		if d := matchFP8Dequant(g, mat2Slot, node, 3, xd); d != nil {
			// Un-transposed weights have shape [E, K, N], so dim 1 is K (bk) and dim 2 is N (bn).
			deq, transposeB, bk, bn = d, false, d.block0, d.block1
		} else {
			return nil
		}
	}
	return emitFP8(g, node, node.outputs[0], append(matched, deq.matched...), fp8BlockGroupedMMWorkerOp,
		[]*pb.OpArg{opSlotArg(xSlot), opSlotArg(deq.weightSlot), opSlotArg(deq.scaleSlot), opSlotArg(offsSlot), intOpArg(bn), intOpArg(bk), &pb.OpArg{Kind: &pb.OpArg_BoolVal{BoolVal: transposeB}}}, om)
}

func matchIndexedFP8Weight(g *ssaGraph, slot uint32, at *ssaNode, needT bool) (w, s, idx uint32, bn, bk int64, matched []*ssaNode, ok bool) {
	cur, tNodes := slot, ([]*ssaNode)(nil)
	if needT {
		if cur, tNodes, ok = peelTransposeLast2(g, slot, at, 3); !ok {
			base, idx0, gNodes, okG := peelDim0Gather(g, slot, at, fp8CastFloat)
			wAll, tNodes2, okT2 := peelTransposeLast2(g, base, at, 3)
			if d := matchFP8Dequant(g, wAll, at, 3, g.meta(wAll).GetDtype()); okG && okT2 && d != nil {
				return d.weightSlot, d.scaleSlot, idx0, d.block0, d.block1, slices.Concat(gNodes, tNodes2, d.matched), true
			}
			return 0, 0, 0, 0, 0, nil, false
		}
	}
	if d := matchFP8Dequant(g, cur, at, 3, g.meta(cur).GetDtype()); d != nil {
		wBase, idxW, wNodes, okW := peelDim0Gather(g, d.weightSlot, at, fp8CastNone)
		sBase, idxS, sNodes, okS := peelDim0Gather(g, d.scaleSlot, at, fp8CastNone)
		if okW && okS && g.meta(wBase).GetShape()[0] == g.meta(sBase).GetShape()[0] {
			a, na := stripSameShape(g, idxW, at, fp8CastNone)
			b, nb := stripSameShape(g, idxS, at, fp8CastNone)
			if a != b {
				var naW, nbW []*ssaNode
				a, naW = stripSameShape(g, a, at, fp8CastWideInt)
				b, nbW = stripSameShape(g, b, at, fp8CastWideInt)
				na, nb = append(na, naW...), append(nb, nbW...)
			}
			if a == b {
				return wBase, sBase, a, d.block0, d.block1, slices.Concat(tNodes, d.matched, wNodes, sNodes, na, nb), true
			}
		}
	}
	if base, idx0, gNodes, okG := peelDim0Gather(g, cur, at, fp8CastFloat); okG {
		if d := matchFP8Dequant(g, base, at, 3, g.meta(base).GetDtype()); d != nil {
			return d.weightSlot, d.scaleSlot, idx0, d.block0, d.block1, slices.Concat(tNodes, gNodes, d.matched), true
		}
	}
	return 0, 0, 0, 0, 0, nil, false
}

func matchFP8Dequant(g *ssaGraph, slot uint32, at *ssaNode, rank int, expectedDtype string) *fp8DequantMatch {
	om := g.meta(slot)
	if !validMeta(om, rank) || !fusedAddRMSNormDtypes[expectedDtype] || om.GetDtype() != expectedDtype {
		return nil
	}
	outShape := om.GetShape()
	lead, d0, d1 := outShape[:rank-2], outShape[rank-2], outShape[rank-1]
	cur, outer := stripSameShape(g, slot, at, fp8CastFloat)
	prod := pureProd(g, cur, at)
	if d0 <= 0 || d1 <= 0 || prod == nil {
		return nil
	}
	// Form A: divisible reshape + block-broadcast multiply + reshape.
	if mulSlot, ok := matchReshape(prod.op); ok {
		mulCur, mid := stripSameShape(g, mulSlot, at, fp8CastFloat)
		if mn, mm := pureProd(g, mulCur, at), g.meta(mulCur); mn != nil && validMeta(mm, rank+2) && fusedAddRMSNormDtypes[mm.GetDtype()] {
			if s0, b0, s1, b1, okB := unpackBlockShape(mm.GetShape(), lead, d0, d1); okB {
				if lhs, rhs, okM := matchBinaryOp(mn.op, "aten.mul.Tensor"); okM {
					for _, pair := range [][2]uint32{{lhs, rhs}, {rhs, lhs}} {
						wCur, wPre := stripSameShape(g, pair[0], at, fp8CastWeight)
						wp := pureProd(g, wCur, at)
						if wp == nil {
							continue
						}
						wSrc, okR := matchReshape(wp.op)
						wSlot, wPost := stripSameShape(g, wSrc, at, fp8CastWeight)
						if okR && slices.Equal(g.meta(wSrc).GetShape(), outShape) && metaMatches(g.meta(wSlot), outShape, fp8WeightDtype) {
							if sSlot, sNodes, okS := matchScaleBroadcastND(g, pair[1], at, lead, s0, b0, s1, b1); okS {
								return &fp8DequantMatch{wSlot, sSlot, b0, b1, slices.Concat(outer, []*ssaNode{prod}, mid, []*ssaNode{mn}, wPre, []*ssaNode{wp}, wPost, sNodes)}
							}
						}
					}
				}
			}
		}
	}
	// Form B: elementwise multiply at (*lead, d0, d1) with expanded or repeated scales.
	if lhs, rhs, okM := matchBinaryOp(prod.op, "aten.mul.Tensor"); okM {
		for _, pair := range [][2]uint32{{lhs, rhs}, {rhs, lhs}} {
			wSlot, wNodes := stripSameShape(g, pair[0], at, fp8CastWeight)
			if metaMatches(g.meta(wSlot), outShape, fp8WeightDtype) {
				if sSlot, b0, b1, sNodes, okS := matchScaleExpanded(g, pair[1], at, outShape); okS {
					return &fp8DequantMatch{wSlot, sSlot, b0, b1, slices.Concat(outer, []*ssaNode{prod}, wNodes, sNodes)}
				}
			}
		}
	}
	return nil
}

func matchScaleBroadcastND(g *ssaGraph, slot uint32, at *ssaNode, lead []int64, s0, b0, s1, b1 int64) (uint32, []*ssaNode, bool) {
	wantBC, wantExp := append(slices.Clone(lead), s0, 1, s1, 1), append(slices.Clone(lead), s0, b0, s1, b1)
	wantBase := append(slices.Clone(lead), s0, s1)
	midA, midB := append(slices.Clone(lead), s0, s1, 1), append(slices.Clone(lead), s0, 1, s1)
	cur, matched := stripSameShape(g, slot, at, fp8CastFloat)
	if !slices.Equal(g.meta(cur).GetShape(), wantBC) {
		p := pureProd(g, cur, at)
		if p == nil || !slices.Equal(g.meta(cur).GetShape(), wantExp) {
			return 0, nil, false
		}
		a, ok := bindOp(p.op, "aten.expand.default", 0, "self", "size", "implicit")
		if !ok {
			return 0, nil, false
		}
		src, okS := argSlot(a[0])
		_, okD := argInts(a[1])
		_, okB := argBool(a[2])
		if !okS || !okD || (a[2] != nil && !okB) || !metaMatches(g.meta(src), wantBC, g.meta(cur).GetDtype()) {
			return 0, nil, false
		}
		cur = peelStep(g, at, p, src, &matched)
	}
	for range 2 {
		if slices.Equal(g.meta(cur).GetShape(), wantBase) {
			break
		}
		p := pureProd(g, cur, at)
		src, ok := matchSingletonInsert(g, p, cur)
		ss := g.meta(src).GetShape()
		if !ok || (!slices.Equal(ss, wantBase) && !slices.Equal(ss, midA) && !slices.Equal(ss, midB)) {
			return 0, nil, false
		}
		cur = peelStep(g, at, p, src, &matched)
	}
	return cur, matched, metaMatches(g.meta(cur), wantBase, fp8ScaleDtype)
}

func matchScaleExpanded(g *ssaGraph, slot uint32, at *ssaNode, outShape []int64) (uint32, int64, int64, []*ssaNode, bool) {
	rank := len(outShape)
	if !validMeta(g.meta(slot), rank) || !slices.Equal(g.meta(slot).GetShape(), outShape) {
		return 0, 0, 0, nil, false
	}
	lead, d0, d1 := outShape[:rank-2], outShape[rank-2], outShape[rank-1]
	// Sub-form B1: optional prefix slices + reshape from 2D expanded broadcast.
	cur, sliced := stripSameShape(g, slot, at, fp8CastFloat)
	for range 2 {
		p := pureProd(g, cur, at)
		src, ok := matchSlice(g, p, cur, rank, rank-1)
		if !ok {
			src, ok = matchSlice(g, p, cur, rank, rank-2)
		}
		if !ok {
			break
		}
		cur = peelStep(g, at, p, src, &sliced)
	}
	if p := pureProd(g, cur, at); p != nil {
		if src, ok := matchReshape(p.op); ok && validMeta(g.meta(src), rank+2) {
			ps := g.meta(cur).GetShape()
			if s0, b0, s1, b1, okB := unpackBlockShape(g.meta(src).GetShape(), lead, ps[rank-2], ps[rank-1]); okB &&
				(d0-1)/b0+1 == s0 && (d1-1)/b1+1 == s1 {
				if base, bNodes, okS := matchScaleBroadcastND(g, src, at, lead, s0, b0, s1, b1); okS {
					return base, b0, b1, slices.Concat(sliced, []*ssaNode{p}, bNodes), true
				}
			}
		}
	}
	// Sub-form B2: two sequential repeat_interleave expansions (with optional prefix slices).
	for _, order := range [][2]int{{rank - 1, rank - 2}, {rank - 2, rank - 1}} {
		mid, f0, n0, ok0 := peelRepeatInterleave(g, slot, at, rank, order[0])
		if !ok0 {
			continue
		}
		base, f1, n1, ok1 := peelRepeatInterleave(g, mid, at, rank, order[1])
		if !ok1 {
			continue
		}
		finalSlot, tail := stripSameShape(g, base, at, fp8CastFloat)
		b0, b1 := f1, f0
		if order[0] == rank-2 {
			b0, b1 = f0, f1
		}
		if metaMatches(g.meta(finalSlot), append(slices.Clone(lead), (d0-1)/b0+1, (d1-1)/b1+1), fp8ScaleDtype) {
			return finalSlot, b0, b1, slices.Concat(n0, n1, tail), true
		}
	}
	return 0, 0, 0, nil, false
}

func peelRepeatInterleave(g *ssaGraph, slot uint32, at *ssaNode, rank, axis int) (uint32, int64, []*ssaNode, bool) {
	origDim := g.meta(slot).GetShape()[axis]
	cur, matched := stripSameShape(g, slot, at, fp8CastFloat)
	if p := pureProd(g, cur, at); p != nil {
		if src, ok := matchSlice(g, p, cur, rank, axis); ok {
			cur = peelStep(g, at, p, src, &matched)
		}
	}
	p := pureProd(g, cur, at)
	if p == nil {
		return 0, 0, nil, false
	}
	a, ok := bindOp(p.op, "aten.repeat_interleave.self_int", 0, "self", "repeats", "dim", "output_size")
	if !ok {
		return 0, 0, nil, false
	}
	cs := g.meta(cur).GetShape()
	src, okS := argSlot(a[0])
	rep, okR := argInt(a[1])
	dim, okD := argInt(a[2])
	outSz, okO := intOr(a[3], cs[axis])
	sm := g.meta(src)
	if !okS || !okR || !okD || !okO || rep <= 0 || normDim(dim, rank) != axis || outSz != cs[axis] ||
		!validMeta(sm, rank) || sm.GetDtype() != g.meta(cur).GetDtype() || cs[axis]%rep != 0 || cs[axis]/rep != sm.GetShape()[axis] ||
		(origDim-1)/rep+1 != sm.GetShape()[axis] || !slices.Equal(sm.GetShape()[:axis], cs[:axis]) || !slices.Equal(sm.GetShape()[axis+1:], cs[axis+1:]) {
		return 0, 0, nil, false
	}
	return src, rep, append(matched, p), true
}

func peelDim0Gather(g *ssaGraph, slot uint32, at *ssaNode, mode fp8CastMode) (uint32, uint32, []*ssaNode, bool) {
	cur, pre := stripSameShape(g, slot, at, mode)
	p, om := pureProd(g, cur, at), g.meta(cur)
	if p == nil || !validMeta(om, 3) || len(p.op.GetKwargs()) != 0 {
		return 0, 0, nil, false
	}
	src, ok := firstSlotArg(p.op)
	args := p.op.GetArgs()
	var idx uint32
	switch p.op.GetOp() {
	case "aten.index_select.default":
		dim, okD := argInt(argAt(args, 1))
		i, okI := argSlot(argAt(args, 2))
		ok, idx = ok && len(args) == 3 && okD && okI && normDim(dim, 3) == 0, i
	case "aten.index.Tensor":
		seq, okSeq := argAt(args, 1).GetKind().(*pb.OpArg_SequenceVal)
		if !ok || len(args) != 2 || !okSeq {
			return 0, 0, nil, false
		}
		items := seq.SequenceVal.GetItems()
		i, okI := argSlot(argAt(items, 0))
		ok, idx = len(items) > 0 && len(items) <= 3 && okI && !slices.ContainsFunc(items[1:], func(it *pb.OpArg) bool { return !isNoneArg(it) }), i
	default:
		return 0, 0, nil, false
	}
	sm, im := g.meta(src), g.meta(idx)
	// Restrict direct gather indices to int32/int64 because aten.index.Tensor treats uint8 as a boolean mask.
	if !ok || !validMeta(sm, 3) || !validMeta(im, 1) || sm.GetShape()[0] <= 0 || sm.GetDtype() != om.GetDtype() ||
		(im.GetDtype() != "int32" && im.GetDtype() != "int64") ||
		om.GetShape()[0] != im.GetShape()[0] || !slices.Equal(sm.GetShape()[1:], om.GetShape()[1:]) {
		return 0, 0, nil, false
	}
	return src, idx, append(pre, p), true
}

func matchSoleSqueeze2D(g *ssaGraph, bmm *ssaNode, axis int, m, n int64, dtype string) *ssaNode {
	out, uses := bmm.outputs[0], g.uses(bmm.outputs[0])
	if g.isGraphOutput(out) || len(uses) != 1 {
		return nil
	}
	u := uses[0]
	src, ok := firstSlotArg(u.op)
	args := u.op.GetArgs()
	if !g.noBarrierBetween(bmm, u) || u.op.GetUnpackOutputs() != 0 || len(u.op.GetKwargs()) != 0 ||
		!ok || src != out || !metaMatches(g.meta(u.outputs[0]), []int64{m, n}, dtype) {
		return nil
	}
	switch u.op.GetOp() {
	case "aten.squeeze.dim":
		if d, okD := argInt(argAt(args, 1)); len(args) == 2 && okD && normDim(d, 3) == axis {
			return u
		}
	case "aten.squeeze.dims":
		if ds, okD := argInts(argAt(args, 1)); len(args) == 2 && okD && len(ds) == 1 && normDim(ds[0], 3) == axis {
			return u
		}
	case "aten.squeeze.default":
		if len(args) == 1 {
			return u
		}
	case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default":
		if _, okR := matchReshape(u.op); okR {
			return u
		}
	}
	return nil
}

func stripSameShape(g *ssaGraph, slot uint32, at *ssaNode, mode fp8CastMode) (uint32, []*ssaNode) {
	var peeled []*ssaNode
	for cur := slot; ; {
		p := pureProd(g, cur, at)
		if p == nil {
			return cur, peeled
		}
		var src uint32
		var ok bool
		switch p.op.GetOp() {
		case "aten.alias.default", "aten.detach.default":
			src, ok = firstSlotArg(p.op)
			ok = ok && len(p.op.GetArgs()) == 1 && len(p.op.GetKwargs()) == 0
		case "aten.contiguous.default", "aten.clone.default":
			if a, okA := bindOp(p.op, p.op.GetOp(), 0, "self", "memory_format"); okA {
				src, ok = argSlot(a[0])
			}
		case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default":
			src, ok = matchReshape(p.op)
		case "aten.slice.Tensor":
			src, ok = matchSlice(g, p, cur, len(g.meta(cur).GetShape()), -1)
		default:
			if mode != fp8CastNone {
				if s, okC := parsePureCast(p.op); okC && sameValidShape(g.meta(s), g.meta(cur), false) {
					sd, cd := g.meta(s).GetDtype(), g.meta(cur).GetDtype()
					if mode == fp8CastWideInt {
						ok = intBitWidth[sd] > 0 && intBitWidth[cd] > 0 &&
							(sd == cd || (sd == "uint8" && intBitWidth[cd] > 8) || (sd != "uint8" && cd != "uint8" && intBitWidth[sd] <= intBitWidth[cd]))
					} else {
						ok = fusedAddRMSNormDtypes[cd] && (fusedAddRMSNormDtypes[sd] || (mode == fp8CastWeight && sd == fp8WeightDtype))
					}
					if ok {
						cur, peeled = s, append(peeled, p)
						continue
					}
				}
			}
			return cur, peeled
		}
		if !ok || !sameValidShape(g.meta(src), g.meta(cur), true) {
			return cur, peeled
		}
		cur, peeled = src, append(peeled, p)
	}
}

func peelTransposeLast2(g *ssaGraph, slot uint32, at *ssaNode, rank int) (uint32, []*ssaNode, bool) {
	cur, pre := stripSameShape(g, slot, at, fp8CastFloat)
	p, cm := pureProd(g, cur, at), g.meta(cur)
	if p == nil || !validMeta(cm, rank) || len(p.op.GetKwargs()) != 0 {
		return 0, nil, false
	}
	src, ok := firstSlotArg(p.op)
	args := p.op.GetArgs()
	switch p.op.GetOp() {
	case "aten.t.default":
		ok = ok && rank == 2 && len(args) == 1
	case "aten.transpose.int":
		d0, ok0 := argInt(argAt(args, 1))
		d1, ok1 := argInt(argAt(args, 2))
		n0, n1 := normDim(d0, rank), normDim(d1, rank)
		ok = ok && len(args) == 3 && ok0 && ok1 && ((n0 == rank-2 && n1 == rank-1) || (n0 == rank-1 && n1 == rank-2))
	case "aten.permute.default":
		dims, okD := argInts(argAt(args, 1))
		ok = ok && len(args) == 2 && okD && len(dims) == rank && (rank == 2 || normDim(dims[0], rank) == 0) &&
			normDim(dims[rank-2], rank) == rank-1 && normDim(dims[rank-1], rank) == rank-2
	default:
		return 0, nil, false
	}
	sm := g.meta(src)
	ss, cs := sm.GetShape(), cm.GetShape()
	if !ok || !validMeta(sm, rank) || sm.GetDtype() != cm.GetDtype() || !slices.Equal(ss[:rank-2], cs[:rank-2]) || ss[rank-2] != cs[rank-1] || ss[rank-1] != cs[rank-2] {
		return 0, nil, false
	}
	return src, append(pre, p), true
}

func matchReshape(op *pb.FunctionOp) (uint32, bool) {
	n := op.GetOp()
	if (n != "aten.view.default" && n != "aten.reshape.default" && n != "aten._unsafe_view.default") ||
		op.GetUnpackOutputs() != 0 || len(op.GetKwargs()) != 0 || len(op.GetArgs()) != 2 {
		return 0, false
	}
	src, okS := argSlot(op.GetArgs()[0])
	_, okD := argInts(op.GetArgs()[1])
	return src, okS && okD
}

func matchSingletonInsert(g *ssaGraph, p *ssaNode, cur uint32) (uint32, bool) {
	if p == nil {
		return 0, false
	}
	if src, ok := matchReshape(p.op); ok {
		return src, g.meta(src).GetDtype() == g.meta(cur).GetDtype()
	}
	if p.op.GetOp() != "aten.unsqueeze.default" || len(p.op.GetKwargs()) != 0 || len(p.op.GetArgs()) != 2 {
		return 0, false
	}
	src, okS := argSlot(p.op.GetArgs()[0])
	dim, okD := argInt(p.op.GetArgs()[1])
	sm, cm := g.meta(src), g.meta(cur)
	outRank := len(cm.GetShape())
	ax := normDim(dim, outRank)
	if !okS || !okD || !validMeta(cm, outRank) || !validMeta(sm, outRank-1) || sm.GetDtype() != cm.GetDtype() || ax < 0 || cm.GetShape()[ax] != 1 {
		return 0, false
	}
	return src, slices.Equal(sm.GetShape()[:ax], cm.GetShape()[:ax]) && slices.Equal(sm.GetShape()[ax:], cm.GetShape()[ax+1:])
}

// matchSlice matches aten.slice.Tensor with start=0 and step=1.
// When axis >= 0, dim must normalize to axis; when axis < 0, any valid dim matches.
func matchSlice(g *ssaGraph, p *ssaNode, cur uint32, rank, axis int) (uint32, bool) {
	if p == nil || rank == 0 {
		return 0, false
	}
	a, ok := bindOp(p.op, "aten.slice.Tensor", 0, "self", "dim", "start", "end", "step")
	if !ok {
		return 0, false
	}
	src, okS := argSlot(a[0])
	dim, okD := int64(0), true
	if a[1] != nil {
		dim, okD = argInt(a[1])
	}
	start, okSt := intOr(a[2], 0)
	step, okSp := intOr(a[4], 1)
	ax := normDim(dim, rank)
	sm, cm := g.meta(src), g.meta(cur)
	if !okS || !okD || !okSt || !okSp || start != 0 || step != 1 || ax < 0 || (axis >= 0 && ax != axis) ||
		!validMeta(sm, rank) || !validMeta(cm, rank) || sm.GetDtype() != cm.GetDtype() {
		return 0, false
	}
	ss, cs := sm.GetShape(), cm.GetShape()
	if !slices.Equal(ss[:ax], cs[:ax]) || !slices.Equal(ss[ax+1:], cs[ax+1:]) || cs[ax] > ss[ax] || (axis >= 0 && cs[ax] <= 0) {
		return 0, false
	}
	end, okE := intOr(a[3], ss[ax])
	if end < 0 {
		end += ss[ax]
	}
	return src, okE && min(max(end, 0), ss[ax]) == cs[ax]
}

func peelStep(g *ssaGraph, at, p *ssaNode, src uint32, matched *[]*ssaNode) uint32 {
	next, post := stripSameShape(g, src, at, fp8CastFloat)
	*matched = slices.Concat(*matched, []*ssaNode{p}, post)
	return next
}

func unpackBlockShape(ms, lead []int64, p0, p1 int64) (s0, b0, s1, b1 int64, ok bool) {
	r := len(lead)
	s0, b0, s1, b1 = ms[r], ms[r+1], ms[r+2], ms[r+3]
	ok = slices.Equal(ms[:r], lead) && s0 > 0 && b0 > 0 && s1 > 0 && b1 > 0 && p0%b0 == 0 && p0/b0 == s0 && p1%b1 == 0 && p1/b1 == s1
	return s0, b0, s1, b1, ok
}

func emitFP8(g *ssaGraph, anchor *ssaNode, oldSlot uint32, matched []*ssaNode, op string, args []*pb.OpArg, meta *pb.SlotMeta) *ssaRewrite {
	rw := g.newRewrite(anchor, matched...)
	rw.replaceSlot(oldSlot, rw.emit(&pb.FunctionOp{Op: op, Args: args, ProvenanceId: firstProvenance(matched...)}, meta)[0])
	return rw
}

func pureProd(g *ssaGraph, slot uint32, at *ssaNode) *ssaNode {
	if p := g.producer(slot); g.noBarrierBetween(p, at) && p.op.GetUnpackOutputs() == 0 {
		return p
	}
	return nil
}

func argAt(a []*pb.OpArg, i int) *pb.OpArg {
	if i < len(a) {
		return a[i]
	}
	return nil
}
func intOr(a *pb.OpArg, def int64) (int64, bool) {
	if isNoneArg(a) {
		return def, true
	}
	return argInt(a)
}
func argInts(a *pb.OpArg) ([]int64, bool) {
	seq, ok := a.GetKind().(*pb.OpArg_SequenceVal)
	if !ok {
		return nil, false
	}
	out := make([]int64, len(seq.SequenceVal.GetItems()))
	for i, it := range seq.SequenceVal.GetItems() {
		v, okI := argInt(it)
		if !okI {
			return nil, false
		}
		out[i] = v
	}
	return out, true
}
func argIsOne(a *pb.OpArg) bool {
	if v, ok := a.GetKind().(*pb.OpArg_IntVal); ok {
		return v.IntVal == 1
	}
	v, ok := a.GetKind().(*pb.OpArg_FloatVal)
	return ok && v.FloatVal == 1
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
func isNeg(d int64) bool { return d < 0 }
func validMeta(m *pb.SlotMeta, rank int) bool {
	return m != nil && m.GetDtype() != "" && len(m.GetShape()) == rank && !slices.ContainsFunc(m.GetShape(), isNeg)
}
func intOpArg(v int64) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_IntVal{IntVal: v}} }
