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

var intBitWidth = map[string]int{"int8": 8, "uint8": 8, "int16": 16, "int32": 32, "int64": 64}

// +ssa:rule=fp8_block_linear,catalog=vxpu::fp8_block_linear,pure=vxpu.fp8_block_linear.default,anchor=Op
type fp8BlockLinearMatch struct {
	// Op is the root linear, mm, or addmm node.
	Op *ssaNode `ssa:"root,op=aten.linear.default|aten.mm.default|aten.addmm.default"`
	// Out is the root floating-point output slot.
	Out uint32 `ssa:"out=Op.0,dtype=$T:fp,rank=1+"`
}

// +ssa:rule=fp8_block_indexed_matvec,catalog=vxpu::fp8_block_indexed_matvec,pure=vxpu.fp8_block_indexed_matvec.default,anchor=BMM
type fp8BlockIndexedMatvecMatch struct {
	// BMM is the root batched matrix multiplication node.
	BMM *ssaNode `ssa:"root,op=aten.bmm.default"`
	// LHS is the left 3D bmm operand.
	LHS uint32 `ssa:"arg=BMM.0:self,dtype=$T:fp,rank=3"`
	// RHS is the right 3D bmm operand.
	RHS uint32 `ssa:"arg=BMM.1:mat2,dtype=$T,rank=3"`
	// Out is the 3D bmm output slot.
	Out uint32 `ssa:"out=BMM.0,dtype=$T,rank=3"`
	// Squeeze optionally matches a sole 2D squeeze or view consumer of Out.
	Squeeze *fp8Squeeze2DMatch `ssa:"sub=Out,optional"`
}

// +ssa:rule=fp8_block_grouped_mm,catalog=vxpu::fp8_block_grouped_mm,pure=vxpu.fp8_block_grouped_mm.default,anchor=Op
type fp8BlockGroupedMMMatch struct {
	// Op is the root aten._grouped_mm.default node.
	Op *ssaNode `ssa:"root,op=aten._grouped_mm.default"`
	// X is the 2D activation tensor.
	X uint32 `ssa:"arg=Op.0:self,dtype=$T:fp,rank=2"`
	// Mat2 is the 3D expert weight tensor.
	Mat2 uint32 `ssa:"arg=Op.1:mat2,dtype=$T,rank=3"`
	// Offs is the 1D int32 group end offsets tensor.
	Offs uint32 `ssa:"arg=Op.2:offs,dtype=int32,rank=1"`
	// Out is the 2D grouped matmul output slot.
	Out uint32 `ssa:"out=Op.0,dtype=$T,rank=2"`
	// Trans optionally matches a last-two-dimension transpose of Mat2.
	Trans *fp8TransposeMatch `ssa:"sub=Mat2,optional"`
	// DirectDequant optionally matches un-transposed backward weights [E, K, N].
	DirectDequant *fp8DequantMatch `ssa:"sub=Mat2,optional"`
}

// +ssa:pattern,check
type fp8DequantMatch struct {
	// In is the dequantized floating-point weight tensor slot.
	In uint32 `ssa:"in,peel=fp_casts,dtype=$T:fp,rank=2+"`
	// Root is the terminal multiply or block-collapse reshape node.
	Root *ssaNode `ssa:"from=In,op=aten.mul.Tensor|aten.view.default|aten.reshape.default|aten._unsafe_view.default"`
	// Arg0 is the first tensor operand of Root.
	Arg0 uint32 `ssa:"arg=Root.0:self"`
	// weight is the float8_e4m3fn weight tensor slot before dequantization.
	weight uint32
	// scale is the float32 block scale tensor slot before broadcasting.
	scale uint32
	// block0 is the block size along the second-to-last weight dimension.
	block0 int64
	// block1 is the block size along the last weight dimension.
	block1 int64
}

// +ssa:pattern,check
type fp8TransposeMatch struct {
	// In is the transposed floating-point tensor slot.
	In uint32 `ssa:"in,peel=fp_casts,dtype=$T:fp,rank=2+"`
	// Trans swaps the last two dimensions of Src.
	Trans *ssaNode `ssa:"from=In,op=aten.t.default|aten.transpose.int|aten.permute.default"`
	// Src is the pre-transpose tensor slot.
	Src uint32 `ssa:"arg=Trans.0:self,dtype=$T,rank=2+"`
}

// +ssa:pattern,check
type fp8Squeeze2DMatch struct {
	// In is the 3D bmm output slot.
	In uint32 `ssa:"in,uses=1"`
	// Squeeze is the sole consumer reducing the singleton matvec dimension.
	Squeeze *ssaNode `ssa:"use=In,op=aten.squeeze.dim|aten.squeeze.dims|aten.squeeze.default|aten.view.default|aten.reshape.default|aten._unsafe_view.default"`
	// Out is the squeezed 2D output slot.
	Out uint32 `ssa:"out=Squeeze.0,dtype=$In,rank=2"`
	// axis is the explicit squeezed dimension (1 or 2), or -1 for rank-independent ops.
	axis int
}

func (m *fp8BlockLinearMatch) rewrite(g *ssaGraph, rw *ssaRewrite) bool {
	xSlot, wSlot, biasSlot, hasBias, needT, ok := parseLinearAnchor(m.Op.op)
	xm, wm := g.meta(xSlot), g.meta(wSlot)
	xs, xd := xm.GetShape(), xm.GetDtype()
	if !ok || !validSlotMetaMin(xm, 1) || (needT && len(xs) != 2) || xs[len(xs)-1] <= 0 ||
		!validSlotMeta(wm, 2) || xd != g.meta(m.Out).GetDtype() || wm.GetDtype() != xd {
		return false
	}
	if needT {
		tr, tNodes, okT := matchFp8Transpose(g, wSlot, m.Op)
		if !okT {
			return false
		}
		wSlot, rw.matched = tr.Src, append(rw.matched, tNodes...)
	}
	deq, dNodes, okD := matchFp8Dequant(g, wSlot, m.Op)
	if !okD {
		return false
	}
	ws := g.meta(deq.weight).GetShape()
	n := ws[0]
	biasArg := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
	if hasBias {
		if !metaMatches(g.meta(biasSlot), []int64{n}, xd) {
			return false
		}
		biasArg = opSlotArg(biasSlot)
	}
	if n <= 0 || ws[1] != xs[len(xs)-1] || !metaMatches(g.meta(m.Out), append(slices.Clone(xs[:len(xs)-1]), n), xd) {
		return false
	}
	rw.matched = append(rw.matched, dNodes...)
	rw.replaceSlot(m.Out, rw.emit(&pb.FunctionOp{
		Op:           fp8BlockLinearWorkerOp,
		Args:         []*pb.OpArg{opSlotArg(xSlot), opSlotArg(deq.weight), opSlotArg(deq.scale), biasArg, intOpArg(deq.block0), intOpArg(deq.block1)},
		ProvenanceId: firstProvenance(rw.matched...),
	}, g.meta(m.Out))[0])
	return true
}

func parseLinearAnchor(op *pb.FunctionOp) (x, w, bias uint32, hasBias, needT, ok bool) {
	switch op.GetOp() {
	case "aten.linear.default":
		if a, okA := bindOp(op, "aten.linear.default", 0, "input", "weight", "bias"); okA {
			x, okX := argSlot(a[0])
			w, okW := argSlot(a[1])
			if isNoneArg(a[2]) {
				return x, w, 0, false, false, okX && okW
			}
			b, okB := argSlot(a[2])
			return x, w, b, true, false, okX && okW && okB
		}
	case "aten.mm.default":
		x, w, ok = matchBinaryOp(op, "aten.mm.default")
		return x, w, 0, false, true, ok
	case "aten.addmm.default":
		if a, okA := bindOp(op, "aten.addmm.default", 0, "self", "mat1", "mat2", "beta", "alpha"); okA {
			b, okB := argSlot(a[0])
			x, okX := argSlot(a[1])
			w, okW := argSlot(a[2])
			isOne := func(v *pb.OpArg) bool {
				fv, okF := v.GetKind().(*pb.OpArg_FloatVal)
				return v == nil || argIntEq(v, 1) || (okF && fv.FloatVal == 1)
			}
			return x, w, b, true, true, okB && okX && okW && isOne(a[3]) && isOne(a[4])
		}
	}
	return 0, 0, 0, false, false, false
}

func (m *fp8BlockIndexedMatvecMatch) rewrite(g *ssaGraph, rw *ssaRewrite) bool {
	xd, ls, rs, om := g.meta(m.LHS).GetDtype(), g.meta(m.LHS).GetShape(), g.meta(m.RHS).GetShape(), g.meta(m.Out)
	if len(m.BMM.op.GetArgs()) != 2 || len(m.BMM.op.GetKwargs()) != 0 ||
		rs[0] != ls[0] || ls[2] != rs[1] || !slices.Equal(om.GetShape(), []int64{ls[0], ls[1], rs[2]}) {
		return false
	}
	if rs[2] == 1 {
		if w, s, idx, bn, bk, nodes, ok := matchIndexedFP8Weight(g, m.LHS, m.BMM, false); ok {
			return m.emitMatvec(g, rw, m.RHS, 2, ls[0], ls[1], ls[2], xd, om, w, s, idx, bn, bk, nodes)
		}
	}
	if ls[1] == 1 {
		if w, s, idx, bn, bk, nodes, ok := matchIndexedFP8Weight(g, m.RHS, m.BMM, true); ok {
			return m.emitMatvec(g, rw, m.LHS, 1, ls[0], rs[2], ls[2], xd, om, w, s, idx, bn, bk, nodes)
		}
	}
	return false
}

func (m *fp8BlockIndexedMatvecMatch) emitMatvec(
	g *ssaGraph, rw *ssaRewrite, x3d uint32, sqDim int, rows, n, k int64, xd string, om *pb.SlotMeta,
	w, s, idx uint32, bn, bk int64, wNodes []*ssaNode,
) bool {
	ws, idxM := g.meta(w).GetShape(), g.meta(idx)
	if n <= 0 || k <= 0 || ws[0] <= 0 || ws[1] != n || ws[2] != k || !validSlotMeta(idxM, 1) || idxM.GetShape()[0] != rows || intBitWidth[idxM.GetDtype()] == 0 {
		return false
	}
	sq := m.Squeeze
	if sq != nil && ((sq.axis >= 0 && sq.axis != sqDim) || !slices.Equal(g.meta(sq.Out).GetShape(), []int64{rows, n})) {
		sq, rw.matched = nil, []*ssaNode{m.BMM}
	}
	rw.matched = append(rw.matched, wNodes...)
	x2d, lifted := x3d, false
	if xCur, xPre := g.stripTransparent(x3d, m.BMM, peelCopies); validSlotMeta(g.meta(xCur), 3) && g.meta(xCur).GetShape()[sqDim] == 1 {
		if xp := g.producer(xCur); g.noBarrierBetween(xp, m.BMM) && xp.op.GetOp() != "aten.expand.default" {
			if src, ok := g.matchTransparentStep(xp.op, xCur, peelShapeOps); ok && metaMatches(g.meta(src), []int64{rows, k}, xd) {
				x2d, lifted, rw.matched = src, true, append(append(rw.matched, xPre...), xp)
			}
		}
	}
	prov := firstProvenance(rw.matched...)
	if !lifted {
		x2d = rw.emit(&pb.FunctionOp{Op: "aten.squeeze.dim", Args: []*pb.OpArg{opSlotArg(x3d), intOpArg(int64(sqDim))}, ProvenanceId: prov}, &pb.SlotMeta{Shape: []int64{rows, k}, Dtype: xd})[0]
	}
	mv := rw.emit(&pb.FunctionOp{
		Op:           fp8BlockIndexedMatvecWorkerOp,
		Args:         []*pb.OpArg{opSlotArg(x2d), opSlotArg(w), opSlotArg(s), opSlotArg(idx), intOpArg(bn), intOpArg(bk)},
		ProvenanceId: prov,
	}, &pb.SlotMeta{Shape: []int64{rows, n}, Dtype: xd})[0]
	if sq != nil {
		rw.replaceSlot(sq.Out, mv)
		return true
	}
	rw.replaceSlot(m.Out, rw.emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(mv), intOpArg(int64(sqDim))}, ProvenanceId: prov}, om)[0])
	return true
}

func (m *fp8BlockGroupedMMMatch) rewrite(g *ssaGraph, rw *ssaRewrite) bool {
	a, ok := bindOp(m.Op.op, "aten._grouped_mm.default", 0, "self", "mat2", "offs", "bias", "out_dtype")
	if !ok || !isNoneArg(a[3]) {
		return false
	}
	xs, ms, om, xd := g.meta(m.X).GetShape(), g.meta(m.Mat2).GetShape(), g.meta(m.Out), g.meta(m.X).GetDtype()
	dt, okDT := a[4].GetKind().(*pb.OpArg_DtypeVal)
	if (!isNoneArg(a[4]) && (!okDT || dt.DtypeVal != xd)) ||
		ms[0] <= 0 || xs[1] <= 0 || ms[2] <= 0 || ms[1] != xs[1] || g.meta(m.Offs).GetShape()[0] != ms[0] || !slices.Equal(om.GetShape(), []int64{xs[0], ms[2]}) {
		return false
	}
	deq, transposeB := m.DirectDequant, false
	var bn, bk int64
	if m.Trans != nil {
		d, dNodes, okD := matchFp8Dequant(g, m.Trans.Src, m.Op)
		if !okD {
			return false
		}
		deq, transposeB, bn, bk, rw.matched = d, true, d.block0, d.block1, append(rw.matched, dNodes...)
	} else if deq != nil {
		// Un-transposed weights have shape [E, K, N], so dim 1 is K (bk) and dim 2 is N (bn).
		bk, bn = deq.block0, deq.block1
	} else {
		return false
	}
	rw.replaceSlot(m.Out, rw.emit(&pb.FunctionOp{
		Op: fp8BlockGroupedMMWorkerOp,
		Args: []*pb.OpArg{
			opSlotArg(m.X), opSlotArg(deq.weight), opSlotArg(deq.scale), opSlotArg(m.Offs),
			intOpArg(bn), intOpArg(bk), {Kind: &pb.OpArg_BoolVal{BoolVal: transposeB}},
		},
		ProvenanceId: firstProvenance(rw.matched...),
	}, om)[0])
	return true
}

func matchIndexedFP8Weight(g *ssaGraph, slot uint32, at *ssaNode, needT bool) (w, s, idx uint32, bn, bk int64, matched []*ssaNode, ok bool) {
	cur, tNodes := slot, ([]*ssaNode)(nil)
	if needT {
		if tr, nodes, okT := matchFp8Transpose(g, slot, at); okT {
			cur, tNodes = tr.Src, nodes
		} else if base, idx0, gNodes, okG := peelDim0Gather(g, slot, at, peelFPCasts); okG {
			if tr2, tNodes2, okT2 := matchFp8Transpose(g, base, at); okT2 {
				if d, dNodes, okD := matchFp8Dequant(g, tr2.Src, at); okD {
					return d.weight, d.scale, idx0, d.block0, d.block1, slices.Concat(gNodes, tNodes2, dNodes), true
				}
			}
			return 0, 0, 0, 0, 0, nil, false
		} else {
			return 0, 0, 0, 0, 0, nil, false
		}
	}
	if d, dNodes, okD := matchFp8Dequant(g, cur, at); okD {
		wBase, idxW, wNodes, okW := peelDim0Gather(g, d.weight, at, peelCopies)
		sBase, idxS, sNodes, okS := peelDim0Gather(g, d.scale, at, peelCopies)
		if okW && okS && g.meta(wBase).GetShape()[0] == g.meta(sBase).GetShape()[0] {
			a, na := g.stripTransparent(idxW, at, peelCopies)
			b, nb := g.stripTransparent(idxS, at, peelCopies)
			if a != b {
				var naW, nbW []*ssaNode
				a, naW = peelWithCast(g, a, at, isWideIntCast)
				b, nbW = peelWithCast(g, b, at, isWideIntCast)
				na, nb = append(na, naW...), append(nb, nbW...)
			}
			if a == b {
				return wBase, sBase, a, d.block0, d.block1, slices.Concat(tNodes, dNodes, wNodes, sNodes, na, nb), true
			}
		}
	}
	if base, idx0, gNodes, okG := peelDim0Gather(g, cur, at, peelFPCasts); okG {
		if d, dNodes, okD := matchFp8Dequant(g, base, at); okD {
			return d.weight, d.scale, idx0, d.block0, d.block1, slices.Concat(tNodes, gNodes, dNodes), true
		}
	}
	return 0, 0, 0, 0, 0, nil, false
}

func (m *fp8DequantMatch) check(g *ssaGraph, at *ssaNode) ([]*ssaNode, bool) {
	outShape := g.meta(m.In).GetShape()
	rank := len(outShape)
	lead, d0, d1 := outShape[:rank-2], outShape[rank-2], outShape[rank-1]
	if d0 <= 0 || d1 <= 0 {
		return nil, false
	}
	// Form A: divisible block reshape -> broadcast multiply -> collapse reshape.
	if m.Root.op.GetOp() != "aten.mul.Tensor" {
		if _, okR := matchReshapeStep(g, m.Root, m.In); !okR {
			return nil, false
		}
		mulSlot, mid := g.stripTransparent(m.Arg0, at, peelFPCasts)
		mul := g.producer(mulSlot)
		if !g.noBarrierBetween(mul, at) || !validSlotMeta(g.meta(mulSlot), rank+2) || !fusedAddRMSNormDtypes[g.meta(mulSlot).GetDtype()] {
			return nil, false
		}
		a0, a1, okM := matchBinaryOp(mul.op, "aten.mul.Tensor")
		s0, b0, s1, b1, okB := unpackBlockShape(g.meta(mulSlot).GetShape(), lead, d0, d1)
		if !okM || !okB {
			return nil, false
		}
		for _, pair := range [2][2]uint32{{a0, a1}, {a1, a0}} {
			wCur, wPre := peelWithCast(g, pair[0], at, isFP8WeightCast)
			wp := g.producer(wCur)
			if !g.noBarrierBetween(wp, at) {
				continue
			}
			wSrc, okR := matchReshapeStep(g, wp, wCur)
			wSlot, wPost := peelWithCast(g, wSrc, at, isFP8WeightCast)
			if !okR || !slices.Equal(g.meta(wSrc).GetShape(), outShape) || !metaMatches(g.meta(wSlot), outShape, fp8WeightDtype) {
				continue
			}
			if sSlot, sNodes, okS := matchScaleBroadcast(g, pair[1], at, lead, s0, b0, s1, b1); okS {
				m.weight, m.scale, m.block0, m.block1 = wSlot, sSlot, b0, b1
				return slices.Concat(mid, []*ssaNode{mul}, wPre, []*ssaNode{wp}, wPost, sNodes), true
			}
		}
		return nil, false
	}
	// Form B: elementwise multiply at full weight shape with expanded or repeated scales.
	if a0, a1, okM := matchBinaryOp(m.Root.op, "aten.mul.Tensor"); okM {
		for _, pair := range [2][2]uint32{{a0, a1}, {a1, a0}} {
			wSlot, wNodes := peelWithCast(g, pair[0], at, isFP8WeightCast)
			if !metaMatches(g.meta(wSlot), outShape, fp8WeightDtype) {
				continue
			}
			if sSlot, b0, b1, sNodes, okS := matchScaleExpanded(g, pair[1], at, outShape); okS {
				m.weight, m.scale, m.block0, m.block1 = wSlot, sSlot, b0, b1
				return append(wNodes, sNodes...), true
			}
		}
	}
	return nil, false
}

func matchScaleBroadcast(g *ssaGraph, slot uint32, at *ssaNode, lead []int64, s0, b0, s1, b1 int64) (uint32, []*ssaNode, bool) {
	wantBase := append(slices.Clone(lead), s0, s1)
	midA, midB := append(slices.Clone(lead), s0, s1, 1), append(slices.Clone(lead), s0, 1, s1)
	wantBC, wantExp := append(slices.Clone(lead), s0, 1, s1, 1), append(slices.Clone(lead), s0, b0, s1, b1)
	cur, matched := g.stripTransparent(slot, at, peelFPCasts)
	if !slices.Equal(g.meta(cur).GetShape(), wantBC) {
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetOp() != "aten.expand.default" {
			return 0, nil, false
		}
		src, ok := g.matchTransparentStep(p.op, cur, peelShapeOps)
		if !ok || !slices.Equal(g.meta(cur).GetShape(), wantExp) || !metaMatches(g.meta(src), wantBC, g.meta(cur).GetDtype()) {
			return 0, nil, false
		}
		next, post := g.stripTransparent(src, at, peelFPCasts)
		cur, matched = next, append(append(matched, p), post...)
	}
	for range 2 {
		if slices.Equal(g.meta(cur).GetShape(), wantBase) {
			break
		}
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetOp() == "aten.expand.default" {
			return 0, nil, false
		}
		src, ok := g.matchTransparentStep(p.op, cur, peelShapeOps)
		if !ok {
			return 0, nil, false
		}
		if ss := g.meta(src).GetShape(); !slices.Equal(ss, wantBase) && !slices.Equal(ss, midA) && !slices.Equal(ss, midB) {
			return 0, nil, false
		}
		next, post := g.stripTransparent(src, at, peelFPCasts)
		cur, matched = next, append(append(matched, p), post...)
	}
	return cur, matched, metaMatches(g.meta(cur), wantBase, fp8ScaleDtype)
}

func matchScaleExpanded(g *ssaGraph, slot uint32, at *ssaNode, outShape []int64) (uint32, int64, int64, []*ssaNode, bool) {
	rank := len(outShape)
	if !validSlotMeta(g.meta(slot), rank) || !slices.Equal(g.meta(slot).GetShape(), outShape) {
		return 0, 0, 0, nil, false
	}
	lead, d0, d1 := outShape[:rank-2], outShape[rank-2], outShape[rank-1]
	// Sub-form B1: optional prefix slices + reshape from 2D expanded broadcast.
	cur, sliced := g.stripTransparent(slot, at, peelFPCasts)
	for range 2 {
		if next, ok := peelPrefixSlice(g, cur, at, func(ax int) bool { return ax == rank-1 || ax == rank-2 }, &sliced); ok {
			cur = next
		} else {
			break
		}
	}
	if p := g.producer(cur); g.noBarrierBetween(p, at) {
		if src, ok := matchReshapeStep(g, p, cur); ok && validSlotMeta(g.meta(src), rank+2) {
			ps := g.meta(cur).GetShape()
			if s0, b0, s1, b1, okB := unpackBlockShape(g.meta(src).GetShape(), lead, ps[rank-2], ps[rank-1]); okB &&
				(d0-1)/b0+1 == s0 && (d1-1)/b1+1 == s1 {
				if base, bNodes, okS := matchScaleBroadcast(g, src, at, lead, s0, b0, s1, b1); okS {
					return base, b0, b1, append(append(sliced, p), bNodes...), true
				}
			}
		}
	}
	// Sub-form B2: two sequential repeat_interleave expansions with optional prefix slices.
	for _, order := range [2][2]int{{rank - 1, rank - 2}, {rank - 2, rank - 1}} {
		mid, f0, n0, ok0 := peelRepeatInterleave(g, slot, at, order[0])
		if !ok0 {
			continue
		}
		if base, f1, n1, ok1 := peelRepeatInterleave(g, mid, at, order[1]); ok1 {
			finalSlot, tail := g.stripTransparent(base, at, peelFPCasts)
			b0, b1 := f1, f0
			if order[0] == rank-2 {
				b0, b1 = f0, f1
			}
			if metaMatches(g.meta(finalSlot), append(slices.Clone(lead), (d0-1)/b0+1, (d1-1)/b1+1), fp8ScaleDtype) {
				return finalSlot, b0, b1, slices.Concat(n0, n1, tail), true
			}
		}
	}
	return 0, 0, 0, nil, false
}

func peelPrefixSlice(g *ssaGraph, cur uint32, at *ssaNode, allowAxis func(int) bool, matched *[]*ssaNode) (uint32, bool) {
	p := g.producer(cur)
	cm := g.meta(cur)
	cs, rank := cm.GetShape(), len(cm.GetShape())
	if !g.noBarrierBetween(p, at) || rank == 0 || !validSlotMeta(cm, rank) {
		return cur, false
	}
	a, ok := bindOp(p.op, "aten.slice.Tensor", 0, "self", "dim", "start", "end", "step")
	if !ok {
		return cur, false
	}
	src, okS := argSlot(a[0])
	ax, okD := 0, true
	if a[1] != nil {
		ax, okD = argNormDim(a[1], rank)
	}
	sm := g.meta(src)
	ss := sm.GetShape()
	if !okS || !okD || !allowAxis(ax) || cs[ax] <= 0 || !validSlotMeta(sm, rank) || sm.GetDtype() != cm.GetDtype() ||
		(!isNoneArg(a[2]) && !argIntEq(a[2], 0)) || (!isNoneArg(a[4]) && !argIntEq(a[4], 1)) ||
		!slices.Equal(ss[:ax], cs[:ax]) || !slices.Equal(ss[ax+1:], cs[ax+1:]) || cs[ax] > ss[ax] {
		return cur, false
	}
	end, okE := ss[ax], true
	if !isNoneArg(a[3]) {
		end, okE = argInt(a[3])
	}
	if end < 0 {
		end += ss[ax]
	}
	if !okE || min(max(end, 0), ss[ax]) != cs[ax] {
		return cur, false
	}
	next, post := g.stripTransparent(src, at, peelFPCasts)
	*matched = append(append(*matched, p), post...)
	return next, true
}

func peelRepeatInterleave(g *ssaGraph, slot uint32, at *ssaNode, axis int) (uint32, int64, []*ssaNode, bool) {
	origDim := g.meta(slot).GetShape()[axis]
	cur, matched := g.stripTransparent(slot, at, peelFPCasts)
	cur, _ = peelPrefixSlice(g, cur, at, func(ax int) bool { return ax == axis }, &matched)
	p := g.producer(cur)
	if !g.noBarrierBetween(p, at) {
		return 0, 0, nil, false
	}
	a, ok := bindOp(p.op, "aten.repeat_interleave.self_int", 0, "self", "repeats", "dim", "output_size")
	if !ok {
		return 0, 0, nil, false
	}
	cm := g.meta(cur)
	cs, rank := cm.GetShape(), len(cm.GetShape())
	src, okS := argSlot(a[0])
	rep, okR := argInt(a[1])
	ax, okD := argNormDim(a[2], rank)
	sm := g.meta(src)
	if !okS || !okR || !okD || rep <= 0 || ax != axis || !validSlotMeta(cm, rank) || !validSlotMeta(sm, rank) || sm.GetDtype() != cm.GetDtype() {
		return 0, 0, nil, false
	}
	ss := sm.GetShape()
	if (!isNoneArg(a[3]) && !argIntEq(a[3], cs[ax])) || cs[ax]%rep != 0 || cs[ax]/rep != ss[ax] || (origDim-1)/rep+1 != ss[ax] ||
		!slices.Equal(ss[:ax], cs[:ax]) || !slices.Equal(ss[ax+1:], cs[ax+1:]) {
		return 0, 0, nil, false
	}
	return src, rep, append(matched, p), true
}

func peelDim0Gather(g *ssaGraph, slot uint32, at *ssaNode, mode ssaPeelMode) (uint32, uint32, []*ssaNode, bool) {
	cur, matched := g.stripTransparent(slot, at, mode)
	p := g.producer(cur)
	if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 || len(p.op.GetKwargs()) != 0 {
		return 0, 0, nil, false
	}
	args, src, idx, ok := p.op.GetArgs(), uint32(0), uint32(0), false
	switch p.op.GetOp() {
	case "aten.index_select.default":
		if len(args) == 3 {
			src, ok = argSlot(args[0])
			dim, okD := argNormDim(args[1], 3)
			var okI bool
			idx, okI = argSlot(args[2])
			ok = ok && okD && okI && dim == 0
		}
	case "aten.index.Tensor":
		if len(args) == 2 {
			if seq, okSeq := args[1].GetKind().(*pb.OpArg_SequenceVal); okSeq {
				if items := seq.SequenceVal.GetItems(); len(items) > 0 && len(items) <= 3 {
					var okI bool
					src, ok = argSlot(args[0])
					idx, okI = argSlot(items[0])
					ok = ok && okI && !slices.ContainsFunc(items[1:], func(it *pb.OpArg) bool { return !isNoneArg(it) })
				}
			}
		}
	}
	sm, om, im := g.meta(src), g.meta(cur), g.meta(idx)
	// Restrict direct gather indices to int32/int64 because aten.index.Tensor treats uint8 as a boolean mask.
	if !ok || !validSlotMeta(om, 3) || !validSlotMeta(sm, 3) || !validSlotMeta(im, 1) ||
		sm.GetDtype() != om.GetDtype() || (im.GetDtype() != "int32" && im.GetDtype() != "int64") ||
		sm.GetShape()[0] <= 0 || om.GetShape()[0] != im.GetShape()[0] || !slices.Equal(sm.GetShape()[1:], om.GetShape()[1:]) {
		return 0, 0, nil, false
	}
	return src, idx, append(matched, p), true
}

func (m *fp8TransposeMatch) check(g *ssaGraph, _ *ssaNode) ([]*ssaNode, bool) {
	ss, cs, args := g.meta(m.Src).GetShape(), g.meta(m.In).GetShape(), m.Trans.op.GetArgs()
	rank := len(cs)
	if len(ss) != rank || len(m.Trans.op.GetKwargs()) != 0 ||
		!slices.Equal(ss[:rank-2], cs[:rank-2]) || ss[rank-2] != cs[rank-1] || ss[rank-1] != cs[rank-2] {
		return nil, false
	}
	switch m.Trans.op.GetOp() {
	case "aten.t.default":
		return nil, rank == 2 && len(args) == 1
	case "aten.transpose.int":
		if len(args) != 3 {
			return nil, false
		}
		n0, ok0 := argNormDim(args[1], rank)
		n1, ok1 := argNormDim(args[2], rank)
		return nil, ok0 && ok1 && ((n0 == rank-2 && n1 == rank-1) || (n0 == rank-1 && n1 == rank-2))
	case "aten.permute.default":
		if len(args) != 2 {
			return nil, false
		}
		seq, ok := args[1].GetKind().(*pb.OpArg_SequenceVal)
		if !ok || len(seq.SequenceVal.GetItems()) != rank {
			return nil, false
		}
		for i, it := range seq.SequenceVal.GetItems() {
			want := i
			if i >= rank-2 {
				want = 2*rank - 3 - i
			}
			if d, okD := argNormDim(it, rank); !okD || d != want {
				return nil, false
			}
		}
		return nil, true
	}
	return nil, false
}

func (m *fp8Squeeze2DMatch) check(g *ssaGraph, _ *ssaNode) ([]*ssaNode, bool) {
	args := m.Squeeze.op.GetArgs()
	src, okS := firstSlotArg(m.Squeeze.op)
	if g.isGraphOutput(m.In) || len(m.Squeeze.op.GetKwargs()) != 0 || !okS || src != m.In {
		return nil, false
	}
	m.axis = -1
	switch m.Squeeze.op.GetOp() {
	case "aten.squeeze.dim":
		if len(args) == 2 {
			if ax, ok := argNormDim(args[1], 3); ok && (ax == 1 || ax == 2) {
				m.axis = ax
				return nil, true
			}
		}
		return nil, false
	case "aten.squeeze.dims":
		if len(args) == 2 {
			if d, ok := argSingleIntSeq(args[1]); ok {
				if d < 0 {
					d += 3
				}
				m.axis = int(d)
				return nil, d == 1 || d == 2
			}
		}
		return nil, false
	case "aten.squeeze.default":
		return nil, len(args) == 1
	default:
		_, ok := matchReshapeStep(g, m.Squeeze, m.Out)
		return nil, ok
	}
}

func peelWithCast(g *ssaGraph, slot uint32, at *ssaNode, allowCast func(src, dst string) bool) (uint32, []*ssaNode) {
	var peeled []*ssaNode
	for cur := slot; ; {
		base, ns := g.stripTransparent(cur, at, peelCopies)
		cur, peeled = base, append(peeled, ns...)
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 {
			return cur, peeled
		}
		src, ok := parsePureCast(p.op)
		if !ok || !sameValidShape(g.meta(src), g.meta(cur), false) || !allowCast(g.meta(src).GetDtype(), g.meta(cur).GetDtype()) {
			return cur, peeled
		}
		cur, peeled = src, append(peeled, p)
	}
}

func matchReshapeStep(g *ssaGraph, p *ssaNode, cur uint32) (uint32, bool) {
	switch p.op.GetOp() {
	case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default":
		return g.matchTransparentStep(p.op, cur, peelShapeOps)
	}
	return 0, false
}

func unpackBlockShape(ms, lead []int64, p0, p1 int64) (s0, b0, s1, b1 int64, ok bool) {
	r := len(lead)
	s0, b0, s1, b1 = ms[r], ms[r+1], ms[r+2], ms[r+3]
	ok = slices.Equal(ms[:r], lead) && s0 > 0 && b0 > 0 && s1 > 0 && b1 > 0 && p0%b0 == 0 && p0/b0 == s0 && p1%b1 == 0 && p1/b1 == s1
	return s0, b0, s1, b1, ok
}

func isFP8WeightCast(src, dst string) bool {
	return fusedAddRMSNormDtypes[dst] && (fusedAddRMSNormDtypes[src] || src == fp8WeightDtype)
}

func isWideIntCast(src, dst string) bool {
	return intBitWidth[src] > 0 && intBitWidth[dst] > 0 &&
		(src == dst || (src == "uint8" && intBitWidth[dst] > 8) || (src != "uint8" && dst != "uint8" && intBitWidth[src] <= intBitWidth[dst]))
}

func intOpArg(v int64) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_IntVal{IntVal: v}} }
