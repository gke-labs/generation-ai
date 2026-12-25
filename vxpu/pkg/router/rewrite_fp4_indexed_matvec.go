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

const (
	fp4IndexedMatvecRuleName  = "fp4_indexed_matvec"
	fp4IndexedMatvecCatalogOp = "vxpu::fp4_indexed_matvec"
	fp4IndexedMatvecWorkerOp  = "vxpu.fp4_indexed_matvec.default"
)

var fp4E2M1LUT = [16]float64{
	0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
	0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
}

// +ssa:rule=fp4_indexed_matvec,catalog=vxpu::fp4_indexed_matvec,pure=vxpu.fp4_indexed_matvec.default,anchor=BMM
type fp4IndexedMatvecMatch struct {
	// BMM is the root batched matrix multiplication node.
	BMM *ssaNode `ssa:"root,op=aten.bmm.default"`
	// LHS is the left 3D bfloat16 bmm operand.
	LHS uint32 `ssa:"arg=BMM.0:self,dtype=bfloat16,rank=3"`
	// RHS is the right 3D bfloat16 bmm operand.
	RHS uint32 `ssa:"arg=BMM.1:mat2,dtype=bfloat16,rank=3"`
	// Out is the 3D bfloat16 bmm output slot.
	Out uint32 `ssa:"out=BMM.0,dtype=bfloat16,rank=3"`
	// Squeeze optionally matches a sole 2D squeeze or view consumer of Out.
	Squeeze *fp8Squeeze2DMatch `ssa:"sub=Out,optional"`
}

func (m *fp4IndexedMatvecMatch) rewrite(g *ssaGraph, rw *ssaRewrite) bool {
	ls, rs, om := g.meta(m.LHS).GetShape(), g.meta(m.RHS).GetShape(), g.meta(m.Out)
	if len(m.BMM.op.GetArgs()) != 2 || len(m.BMM.op.GetKwargs()) != 0 ||
		rs[0] != ls[0] || ls[2] != rs[1] || !slices.Equal(om.GetShape(), []int64{ls[0], ls[1], rs[2]}) {
		return false
	}
	if rs[2] == 1 {
		if w, s, idx1d, luts, wNodes, ok := matchIndexedFP4Weight(g, m.LHS, m.BMM, false); ok &&
			m.emitMatvec(g, rw, m.RHS, 2, ls[0], ls[1], ls[2], om, w, s, idx1d, luts, wNodes) {
			return true
		}
	}
	if ls[1] == 1 {
		if w, s, idx1d, luts, wNodes, ok := matchIndexedFP4Weight(g, m.RHS, m.BMM, true); ok {
			return m.emitMatvec(g, rw, m.LHS, 1, ls[0], rs[2], ls[2], om, w, s, idx1d, luts, wNodes)
		}
	}
	return false
}

func (m *fp4IndexedMatvecMatch) emitMatvec(
	g *ssaGraph, rw *ssaRewrite, x3d uint32, sqDim int, rows, n, k int64, om *pb.SlotMeta,
	w, s, idx1d uint32, luts []uint32, wNodes []*ssaNode,
) bool {
	wm, sm, idxM := g.meta(w), g.meta(s), g.meta(idx1d)
	ws, ss := wm.GetShape(), sm.GetShape()
	if n <= 0 || k <= 0 || k%2 != 0 ||
		!validSlotMeta(wm, 3) || !isFP4WeightDtype(wm.GetDtype()) || ws[0] <= 0 || ws[1] != n || ws[2] != k/2 ||
		!validSlotMeta(sm, 3) || !isFP4ScaleDtype(sm.GetDtype()) || ss[0] != ws[0] || ss[1] != n || ss[2] <= 0 || k%ss[2] != 0 ||
		!validSlotMeta(idxM, 1) || idxM.GetShape()[0] != rows || (idxM.GetDtype() != "int32" && idxM.GetDtype() != "int64") ||
		isMutatedPath(g, append([]uint32{w, s}, luts...)) {
		return false
	}
	return emitIndexedMatvec(g, rw, m.BMM, m.Out, m.Squeeze, x3d, sqDim, rows, n, k, om, idx1d, wNodes, fp4IndexedMatvecWorkerOp, w, s)
}

func matchIndexedFP4Weight(g *ssaGraph, slot uint32, at *ssaNode, needT bool) (w, s, idx uint32, luts []uint32, matched []*ssaNode, ok bool) {
	cur, tNodes := slot, ([]*ssaNode)(nil)
	if needT {
		if src, nodes, okT := peelBF16LastTwoTranspose(g, slot, at); okT {
			cur, tNodes = src, nodes
		} else if base, idx0, gNodes, okG := peelDim0Gather(g, slot, at, peelFPCasts); okG {
			if src2, tNodes2, okT2 := peelBF16LastTwoTranspose(g, base, at); okT2 {
				if w0, s0, luts0, dNodes, okD := matchFP4Dequant(g, src2, at); okD {
					return w0, s0, idx0, luts0, slices.Concat(gNodes, tNodes2, dNodes), true
				}
			}
			return 0, 0, 0, nil, nil, false
		} else {
			return 0, 0, 0, nil, nil, false
		}
	}
	if wSel, sSel, luts0, dNodes, okD := matchFP4Dequant(g, cur, at); okD {
		wBase, idxW, wNodes, okW := peelDim0Gather(g, wSel, at, peelCopies)
		sBase, idxS, sNodes, okS := peelDim0Gather(g, sSel, at, peelCopies)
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
				wBase, vNodes := peelPackedByteView(g, wBase, at)
				return wBase, sBase, a, luts0, slices.Concat(tNodes, dNodes, wNodes, vNodes, sNodes, na, nb), true
			}
		}
	}
	if base, idx0, gNodes, okG := peelDim0Gather(g, cur, at, peelFPCasts); okG {
		if w0, s0, luts0, dNodes, okD := matchFP4Dequant(g, base, at); okD {
			return w0, s0, idx0, luts0, slices.Concat(tNodes, gNodes, dNodes), true
		}
	}
	return 0, 0, 0, nil, nil, false
}

func matchFP4Dequant(g *ssaGraph, slot uint32, at *ssaNode) (w, s uint32, luts []uint32, matched []*ssaNode, ok bool) {
	cur, pre := g.stripTransparent(slot, at, peelFPCasts)
	cm := g.meta(cur)
	if !validSlotMeta(cm, 3) || !isFP4WorkDtype(cm.GetDtype()) {
		return 0, 0, nil, nil, false
	}
	cs := cm.GetShape()
	d0, n, k := cs[0], cs[1], cs[2]
	flat := g.producer(cur)
	if n <= 0 || k <= 0 || k%2 != 0 || !g.noBarrierBetween(flat, at) || flat.op.GetUnpackOutputs() != 0 {
		return 0, 0, nil, nil, false
	}
	mulRaw, okF := matchReshapeOrFlatten(g, flat, cur, 4, 2, 3)
	if !okF {
		return 0, 0, nil, nil, false
	}
	mulSlot, mid := g.stripTransparent(mulRaw, at, peelFPCasts)
	mm, mul := g.meta(mulSlot), g.producer(mulSlot)
	if !g.noBarrierBetween(mul, at) || !validSlotMeta(mm, 4) || !isFP4WorkDtype(mm.GetDtype()) {
		return 0, 0, nil, nil, false
	}
	ms := mm.GetShape()
	numBlocks, blockSize := ms[2], ms[3]
	a0, a1, okM := matchBinaryOp(mul.op, "aten.mul.Tensor")
	if !okM || ms[0] != d0 || ms[1] != n || numBlocks <= 0 || blockSize <= 0 || k%numBlocks != 0 || k/numBlocks != blockSize {
		return 0, 0, nil, nil, false
	}
	for _, pair := range [2][2]uint32{{a0, a1}, {a1, a0}} {
		if sSlot, sNodes, okS := matchFP4Scale(g, pair[1], at, d0, n, numBlocks, blockSize); okS {
			if wSlot, lutSlots, vNodes, okV := matchFP4Vals(g, pair[0], at, d0, n, k, numBlocks, blockSize); okV {
				return wSlot, sSlot, lutSlots, slices.Concat(pre, []*ssaNode{flat}, mid, []*ssaNode{mul}, vNodes, sNodes), true
			}
		}
	}
	return 0, 0, nil, nil, false
}

func matchFP4Scale(g *ssaGraph, slot uint32, at *ssaNode, d0, n, numBlocks, blockSize int64) (uint32, []*ssaNode, bool) {
	wantBase, wantBC, wantExp := []int64{d0, n, numBlocks}, []int64{d0, n, numBlocks, 1}, []int64{d0, n, numBlocks, blockSize}
	cur, matched := peelWithCast(g, slot, at, isFP4ScaleCast)
	if p := g.producer(cur); g.noBarrierBetween(p, at) && p.op.GetOp() == "aten.expand.default" {
		src, ok := g.matchTransparentStep(p.op, cur, peelShapeOps)
		if !ok || !slices.Equal(g.meta(cur).GetShape(), wantExp) || !metaMatches(g.meta(src), wantBC, g.meta(cur).GetDtype()) {
			return 0, nil, false
		}
		next, post := peelWithCast(g, src, at, isFP4ScaleCast)
		cur, matched = next, slices.Concat(matched, []*ssaNode{p}, post)
	}
	p := g.producer(cur)
	if !slices.Equal(g.meta(cur).GetShape(), wantBC) || !g.noBarrierBetween(p, at) || p.op.GetOp() == "aten.expand.default" {
		return 0, nil, false
	}
	src, ok := g.matchTransparentStep(p.op, cur, peelShapeOps)
	if !ok || !slices.Equal(g.meta(src).GetShape(), wantBase) {
		return 0, nil, false
	}
	sSlot, tail := peelWithCast(g, src, at, isFP4ScaleCast)
	if sm := g.meta(sSlot); !validSlotMeta(sm, 3) || !slices.Equal(sm.GetShape(), wantBase) || !isFP4ScaleDtype(sm.GetDtype()) {
		return 0, nil, false
	}
	return sSlot, slices.Concat(matched, []*ssaNode{p}, tail), true
}

func matchFP4Vals(g *ssaGraph, slot uint32, at *ssaNode, d0, n, k, numBlocks, blockSize int64) (uint32, []uint32, []*ssaNode, bool) {
	kHalf := k / 2
	wantStacked, wantFlat, wantBlk := []int64{d0, n, kHalf, 2}, []int64{d0, n, k}, []int64{d0, n, numBlocks, blockSize}
	cur, matched := g.stripTransparent(slot, at, peelFPCasts)
	var stack *ssaNode
	for step := range 3 {
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 {
			return 0, nil, nil, false
		}
		if p.op.GetOp() == "aten.stack.default" && slices.Equal(g.meta(cur).GetShape(), wantStacked) && isFP4WorkDtype(g.meta(cur).GetDtype()) {
			stack = p
			break
		}
		if step == 2 {
			return 0, nil, nil, false
		}
		var src uint32
		var ok bool
		if slices.Equal(g.meta(cur).GetShape(), wantFlat) {
			src, ok = matchReshapeOrFlatten(g, p, cur, 4, 2, 3)
		} else if slices.Equal(g.meta(cur).GetShape(), wantBlk) {
			src, ok = matchReshapeStep(g, p, cur)
		}
		if !ok || (!slices.Equal(g.meta(src).GetShape(), wantFlat) && !slices.Equal(g.meta(src).GetShape(), wantStacked)) {
			return 0, nil, nil, false
		}
		next, post := g.stripTransparent(src, at, peelFPCasts)
		cur, matched = next, slices.Concat(matched, []*ssaNode{p}, post)
	}
	a, ok := bindOp(stack.op, "aten.stack.default", 0, "tensors", "dim")
	if !ok || a[1] == nil {
		return 0, nil, nil, false
	}
	dim, okD := argNormDim(a[1], 4)
	seq, okSeq := a[0].GetKind().(*pb.OpArg_SequenceVal)
	if !okD || dim != 3 || !okSeq || len(seq.SequenceVal.GetItems()) != 2 {
		return 0, nil, nil, false
	}
	lowSlot, okL := argSlot(seq.SequenceVal.GetItems()[0])
	highSlot, okH := argSlot(seq.SequenceVal.GetItems()[1])
	if !okL || !okH {
		return 0, nil, nil, false
	}
	bLow, lutLow, lowNodes, okLow := matchFP4Nibble(g, lowSlot, at, d0, n, kHalf, false)
	bHigh, lutHigh, highNodes, okHigh := matchFP4Nibble(g, highSlot, at, d0, n, kHalf, true)
	if !okLow || !okHigh {
		return 0, nil, nil, false
	}
	wLow, vLow := peelPackedByteView(g, bLow, at)
	wHigh, vHigh := peelPackedByteView(g, bHigh, at)
	if wLow != wHigh {
		return 0, nil, nil, false
	}
	return wLow, []uint32{lutLow, lutHigh}, slices.Concat(matched, []*ssaNode{stack}, lowNodes, highNodes, vLow, vHigh), true
}

func matchFP4Nibble(g *ssaGraph, slot uint32, at *ssaNode, d0, n, kHalf int64, high bool) (uint32, uint32, []*ssaNode, bool) {
	wantShape := []int64{d0, n, kHalf}
	cur, matched := g.stripTransparent(slot, at, peelFPCasts)
	cm, idxOp := g.meta(cur), g.producer(cur)
	if !g.noBarrierBetween(idxOp, at) || idxOp.op.GetOp() != "aten.index.Tensor" ||
		idxOp.op.GetUnpackOutputs() != 0 || len(idxOp.op.GetArgs()) != 2 || len(idxOp.op.GetKwargs()) != 0 ||
		!validSlotMeta(cm, 3) || !slices.Equal(cm.GetShape(), wantShape) || !isFP4WorkDtype(cm.GetDtype()) {
		return 0, 0, nil, false
	}
	tableSlot, okT := argSlot(idxOp.op.GetArgs()[0])
	seq, okSeq := idxOp.op.GetArgs()[1].GetKind().(*pb.OpArg_SequenceVal)
	if !okT || !okSeq || len(seq.SequenceVal.GetItems()) != 1 {
		return 0, 0, nil, false
	}
	nibIdx, okI := argSlot(seq.SequenceVal.GetItems()[0])
	im := g.meta(nibIdx)
	if !okI || !validSlotMeta(im, 3) || !slices.Equal(im.GetShape(), wantShape) || (im.GetDtype() != "int32" && im.GetDtype() != "int64") {
		return 0, 0, nil, false
	}
	lutRoot, lutNodes, okLUT := matchFP4LUT(g, tableSlot, at)
	if !okLUT {
		return 0, 0, nil, false
	}
	nibCur, castNodes := peelWithCast(g, nibIdx, at, isWideIntCast)
	matched = slices.Concat(matched, []*ssaNode{idxOp}, lutNodes, castNodes)

	var bitOp *ssaNode
	var src uint32
	if !high {
		bitOp = g.producer(nibCur)
		var okAnd bool
		if src, okAnd = matchScalarBitOp(g, bitOp, at, "aten.bitwise_and.Scalar", 15); !okAnd {
			return 0, 0, nil, false
		}
	} else {
		if p := g.producer(nibCur); g.noBarrierBetween(p, at) {
			if s, okAnd := matchScalarBitOp(g, p, at, "aten.bitwise_and.Scalar", 15); okAnd {
				next, mid := peelWithCast(g, s, at, isUint8WideningCast)
				nibCur, matched = next, slices.Concat(matched, []*ssaNode{p}, mid)
			}
		}
		bitOp = g.producer(nibCur)
		var okShr bool
		if src, okShr = matchScalarBitOp(g, bitOp, at, "aten.bitwise_right_shift.Scalar", 4); !okShr {
			if src, okShr = matchScalarBitOp(g, bitOp, at, "aten.__rshift__.Scalar", 4); !okShr {
				return 0, 0, nil, false
			}
		}
	}
	bSlot, tail := peelWithCast(g, src, at, isUint8WideningCast)
	if !metaMatches(g.meta(bSlot), wantShape, "uint8") {
		return 0, 0, nil, false
	}
	return bSlot, lutRoot, slices.Concat(matched, []*ssaNode{bitOp}, tail), true
}

func matchScalarBitOp(g *ssaGraph, p, at *ssaNode, opName string, val int64) (uint32, bool) {
	if !g.noBarrierBetween(p, at) || p.op.GetOp() != opName || p.op.GetUnpackOutputs() != 0 ||
		len(p.op.GetArgs()) != 2 || len(p.op.GetKwargs()) != 0 || !argIntEq(p.op.GetArgs()[1], val) {
		return 0, false
	}
	return argSlot(p.op.GetArgs()[0])
}

func matchFP4LUT(g *ssaGraph, slot uint32, at *ssaNode) (uint32, []*ssaNode, bool) {
	var matched []*ssaNode
	cur := slot
	for {
		next, peeled := g.stripTransparent(cur, at, peelFPCasts)
		cur, matched = next, append(matched, peeled...)
		p := g.producer(cur)
		if g.noBarrierBetween(p, at) && p.op.GetUnpackOutputs() == 0 &&
			p.op.GetOp() == "aten.lift_fresh_copy.default" && len(p.op.GetArgs()) == 1 && len(p.op.GetKwargs()) == 0 {
			if src, ok := argSlot(p.op.GetArgs()[0]); ok && sameValidShape(g.meta(src), g.meta(cur), true) {
				cur, matched = src, append(matched, p)
				continue
			}
		}
		break
	}
	cm, p := g.meta(cur), g.producer(cur)
	if !validSlotMeta(cm, 1) || cm.GetShape()[0] != 16 || (!fusedAddRMSNormDtypes[cm.GetDtype()] && cm.GetDtype() != "float64") ||
		!g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 {
		return 0, nil, false
	}
	var dataArg *pb.OpArg
	switch p.op.GetOp() {
	case "aten.tensor.default":
		a, ok := bindOp(p.op, "aten.tensor.default", 0, "data", "dtype", "device", "requires_grad", "pin_memory")
		if !ok {
			return 0, nil, false
		}
		dataArg = a[0]
	case "aten.new_tensor.default":
		a, ok := bindOp(p.op, "aten.new_tensor.default", 0, "self", "data", "dtype", "device", "requires_grad", "pin_memory")
		if !ok {
			return 0, nil, false
		}
		dataArg = a[1]
	default:
		return 0, nil, false
	}
	seq, ok := dataArg.GetKind().(*pb.OpArg_SequenceVal)
	if !ok || len(seq.SequenceVal.GetItems()) != len(fp4E2M1LUT) {
		return 0, nil, false
	}
	for i, item := range seq.SequenceVal.GetItems() {
		if v, okF := argFiniteFloat(item); !okF || v != fp4E2M1LUT[i] {
			return 0, nil, false
		}
	}
	return cur, append(matched, p), true
}

func peelPackedByteView(g *ssaGraph, slot uint32, at *ssaNode) (uint32, []*ssaNode) {
	cur, pre := g.stripTransparent(slot, at, peelCopies)
	p := g.producer(cur)
	if !g.noBarrierBetween(p, at) || p.op.GetOp() != "aten.view.dtype" || p.op.GetUnpackOutputs() != 0 {
		return cur, pre
	}
	a, ok := bindOp(p.op, "aten.view.dtype", 0, "self", "dtype")
	if !ok {
		return cur, pre
	}
	src, okS := argSlot(a[0])
	dt, okDT := a[1].GetKind().(*pb.OpArg_DtypeVal)
	if !okS || !okDT || dt.DtypeVal != "uint8" || !sameValidShape(g.meta(src), g.meta(cur), false) || !isFP4WeightDtype(g.meta(src).GetDtype()) {
		return cur, pre
	}
	return src, append(pre, p)
}

func isFP4WeightDtype(d string) bool { return d == "uint8" || d == "int8" }
func isFP4ScaleDtype(d string) bool {
	return d == "float8_e8m0fnu" || d == "float32" || d == "bfloat16"
}
func isFP4WorkDtype(d string) bool { return d == "bfloat16" || d == "float32" }
func isFP4ScaleCast(src, dst string) bool {
	return ((src == "float8_e8m0fnu" || src == "bfloat16") && isFP4WorkDtype(dst)) || (src == "float32" && dst == "float32")
}
func isUint8WideningCast(src, dst string) bool {
	return src == dst || (src == "uint8" && intBitWidth[dst] > 8)
}
