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
	bf16IndexedMatvecRuleName  = "bf16_indexed_matvec"
	bf16IndexedMatvecCatalogOp = "vxpu::bf16_indexed_matvec"
	bf16IndexedMatvecWorkerOp  = "vxpu.bf16_indexed_matvec.default"
)

// +ssa:rule=bf16_indexed_matvec,catalog=vxpu::bf16_indexed_matvec,pure=vxpu.bf16_indexed_matvec.default,anchor=BMM
type bf16IndexedMatvecMatch struct {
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

type bf16MatvecInput struct {
	// slot is the lifted activation tensor slot passed to or reshaped for the fused op.
	slot uint32
	// hasShape reports whether slot already carries a concrete (m, topK) decomposition.
	hasShape bool
	// flat2D reports whether slot is a flattened 2D [rows, K] activation tensor.
	flat2D bool
	// m is the token count when hasShape is true.
	m int64
	// topK is the active expert count per token when hasShape is true.
	topK int64
	// nodes holds peeled activation ops for barrier checks and provenance.
	nodes []*ssaNode
}

func (m *bf16IndexedMatvecMatch) rewrite(g *ssaGraph, rw *ssaRewrite) bool {
	ls, rs, om := g.meta(m.LHS).GetShape(), g.meta(m.RHS).GetShape(), g.meta(m.Out)
	if len(m.BMM.op.GetArgs()) != 2 || len(m.BMM.op.GetKwargs()) != 0 ||
		rs[0] != ls[0] || ls[2] != rs[1] || !slices.Equal(om.GetShape(), []int64{ls[0], ls[1], rs[2]}) {
		return false
	}
	if rs[2] == 1 {
		if w, idx1d, wNodes, ok := peelDim0Gather(g, m.LHS, m.BMM, peelCopies); ok {
			if m.emitMatvec(g, rw, m.RHS, 2, ls[0], ls[1], ls[2], om, w, idx1d, wNodes) {
				return true
			}
		}
	}
	if ls[1] == 1 {
		if w, idx1d, wNodes, ok := matchIndexedBF16WeightTransposed(g, m.RHS, m.BMM); ok {
			return m.emitMatvec(g, rw, m.LHS, 1, ls[0], rs[2], ls[2], om, w, idx1d, wNodes)
		}
	}
	return false
}

func (m *bf16IndexedMatvecMatch) emitMatvec(
	g *ssaGraph, rw *ssaRewrite, x3d uint32, sqDim int, rows, n, k int64, om *pb.SlotMeta,
	w, idx1d uint32, wNodes []*ssaNode,
) bool {
	wm, idxM := g.meta(w), g.meta(idx1d)
	ws := wm.GetShape()
	if n <= 0 || k <= 0 || !validSlotMeta(wm, 3) || wm.GetDtype() != "bfloat16" ||
		ws[0] <= 0 || ws[1] != n || ws[2] != k ||
		!validSlotMeta(idxM, 1) || idxM.GetShape()[0] != rows ||
		(idxM.GetDtype() != "int32" && idxM.GetDtype() != "int64") ||
		isMutatedPath(g, []uint32{w}) {
		return false
	}
	// Leave dequantized FP8 and FP4 expert banks to their specialized rules.
	if _, _, isFP8 := matchFp8Dequant(g, w, m.BMM); isFP8 {
		return false
	}
	if _, _, _, _, isFP4 := matchFP4Dequant(g, w, m.BMM); isFP4 {
		return false
	}
	return emitIndexedMatvec(g, rw, m.BMM, m.Out, m.Squeeze, x3d, sqDim, rows, n, k, om, idx1d, wNodes, bf16IndexedMatvecWorkerOp, w)
}

func emitIndexedMatvec(
	g *ssaGraph, rw *ssaRewrite, bmm *ssaNode, outSlot uint32, sq *fp8Squeeze2DMatch,
	x3d uint32, sqDim int, rows, n, k int64, om *pb.SlotMeta,
	idx1d uint32, wNodes []*ssaNode, workerOp string, weightSlots ...uint32,
) bool {
	idxM := g.meta(idx1d)
	idx2d, idxMCount, idxTopK, idxNodes, hasIdx2D := peelExpertIndices2D(g, idx1d, bmm, rows)
	xInfo := peelBF16MatvecInput(g, x3d, bmm, sqDim, rows, k)
	mTokens, topK := rows, int64(1)
	switch {
	case xInfo.hasShape && hasIdx2D:
		if xInfo.m != idxMCount || xInfo.topK != idxTopK {
			return false
		}
		mTokens, topK = xInfo.m, xInfo.topK
	case xInfo.hasShape:
		mTokens, topK = xInfo.m, xInfo.topK
	case hasIdx2D:
		mTokens, topK = idxMCount, idxTopK
	}

	if sq != nil && ((sq.axis >= 0 && sq.axis != sqDim) || !slices.Equal(g.meta(sq.Out).GetShape(), []int64{rows, n})) {
		sq, rw.matched = nil, []*ssaNode{bmm}
	}
	rw.matched = slices.Concat(rw.matched, wNodes, idxNodes, xInfo.nodes)

	var view3DOut uint32
	hasView3D := false
	if sq != nil && slotPrivate(g, sq.Out) {
		v := g.uses(sq.Out)[0]
		if g.noBarrierBetween(v, bmm) && v.op.GetUnpackOutputs() == 0 {
			if src, ok := matchReshapeStep(g, v, v.outputs[0]); ok && src == sq.Out &&
				metaMatches(g.meta(v.outputs[0]), []int64{mTokens, topK, n}, "bfloat16") {
				view3DOut, hasView3D = v.outputs[0], true
				rw.matched = append(rw.matched, v)
			}
		}
	}

	prov := firstProvenance(rw.matched...)
	emitReshape := func(slot uint32, shape []int64, dtype string) uint32 {
		return rw.emit(&pb.FunctionOp{
			Op: "aten.reshape.default", Args: []*pb.OpArg{opSlotArg(slot), intSeqOpArg(shape)}, ProvenanceId: prov,
		}, &pb.SlotMeta{Shape: shape, Dtype: dtype})[0]
	}

	xIn := xInfo.slot
	if !xInfo.hasShape {
		if topK == 1 && !xInfo.flat2D {
			xIn = rw.emit(&pb.FunctionOp{
				Op: "aten.squeeze.dim", Args: []*pb.OpArg{opSlotArg(x3d), intOpArg(int64(sqDim))}, ProvenanceId: prov,
			}, &pb.SlotMeta{Shape: []int64{rows, k}, Dtype: "bfloat16"})[0]
		} else if topK > 1 {
			xIn = emitReshape(xIn, []int64{mTokens, topK, k}, "bfloat16")
		}
	}
	idxIn := idx2d
	if !hasIdx2D {
		if topK == 1 {
			idxIn = rw.emit(&pb.FunctionOp{
				Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(idx1d), intOpArg(1)}, ProvenanceId: prov,
			}, &pb.SlotMeta{Shape: []int64{rows, 1}, Dtype: idxM.GetDtype()})[0]
		} else {
			idxIn = emitReshape(idx1d, []int64{mTokens, topK}, idxM.GetDtype())
		}
	}

	args := make([]*pb.OpArg, 0, len(weightSlots)+2)
	args = append(args, opSlotArg(xIn))
	for _, ws := range weightSlots {
		args = append(args, opSlotArg(ws))
	}
	args = append(args, opSlotArg(idxIn))
	mv := rw.emit(&pb.FunctionOp{
		Op: workerOp, Args: args, ProvenanceId: prov,
	}, &pb.SlotMeta{Shape: []int64{mTokens, topK, n}, Dtype: "bfloat16"})[0]

	switch {
	case hasView3D:
		rw.replaceSlot(view3DOut, mv)
	case sq != nil:
		rw.replaceSlot(sq.Out, emitReshape(mv, []int64{rows, n}, "bfloat16"))
	case slices.Equal([]int64{mTokens, topK, n}, om.GetShape()):
		rw.replaceSlot(outSlot, mv)
	default:
		rw.replaceSlot(outSlot, emitReshape(mv, om.GetShape(), "bfloat16"))
	}
	return true
}

func matchIndexedBF16WeightTransposed(g *ssaGraph, slot uint32, at *ssaNode) (w, idx1d uint32, nodes []*ssaNode, ok bool) {
	if src, tNodes, okT := peelBF16LastTwoTranspose(g, slot, at); okT {
		if w, idx1d, gNodes, okG := peelDim0Gather(g, src, at, peelCopies); okG {
			return w, idx1d, append(tNodes, gNodes...), true
		}
	}
	if base, idx1d, gNodes, okG := peelDim0Gather(g, slot, at, peelCopies); okG {
		if src, tNodes, okT := peelBF16LastTwoTranspose(g, base, at); okT {
			return src, idx1d, append(gNodes, tNodes...), true
		}
	}
	return 0, 0, nil, false
}

func peelBF16LastTwoTranspose(g *ssaGraph, slot uint32, at *ssaNode) (uint32, []*ssaNode, bool) {
	cur, pre := g.stripTransparent(slot, at, peelCopies)
	p := g.producer(cur)
	if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 ||
		(p.op.GetOp() != "aten.transpose.int" && p.op.GetOp() != "aten.permute.default") {
		return 0, nil, false
	}
	src, okS := opSlot(p.op, 0, "self")
	if !okS || !validSlotMeta(g.meta(cur), 3) || !validSlotMeta(g.meta(src), 3) ||
		g.meta(cur).GetDtype() != "bfloat16" || g.meta(src).GetDtype() != "bfloat16" {
		return 0, nil, false
	}
	if _, ok := (&fp8TransposeMatch{In: cur, Trans: p, Src: src}).check(g, at); !ok {
		return 0, nil, false
	}
	return src, append(pre, p), true
}

func peelExpertIndices2D(g *ssaGraph, idx1d uint32, at *ssaNode, rows int64) (idx2d uint32, m, topK int64, nodes []*ssaNode, ok bool) {
	cur, pre := peelWithCast(g, idx1d, at, isInt32To64Cast)
	p := g.producer(cur)
	if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 {
		return 0, 0, 0, nil, false
	}
	src, okSrc := matchReshapeOrFlatten(g, p, cur, 2, 0, 1)
	if !okSrc {
		return 0, 0, 0, nil, false
	}
	src, post := peelWithCast(g, src, at, isInt32To64Cast)
	sm := g.meta(src)
	if !validSlotMeta(sm, 2) || (sm.GetDtype() != "int32" && sm.GetDtype() != "int64") {
		return 0, 0, 0, nil, false
	}
	m, topK = sm.GetShape()[0], sm.GetShape()[1]
	if m < 0 || topK <= 0 || rows%topK != 0 || rows/topK != m {
		return 0, 0, 0, nil, false
	}
	return src, m, topK, slices.Concat(pre, []*ssaNode{p}, post), true
}

func peelBF16MatvecInput(g *ssaGraph, x3d uint32, at *ssaNode, sqDim int, rows, k int64) bf16MatvecInput {
	xCur, xPre := g.stripTransparent(x3d, at, peelCopies)
	if !validSlotMeta(g.meta(xCur), 3) || g.meta(xCur).GetShape()[sqDim] != 1 {
		return bf16MatvecInput{slot: x3d}
	}
	xp := g.producer(xCur)
	if !g.noBarrierBetween(xp, at) || xp.op.GetOp() == "aten.expand.default" {
		return bf16MatvecInput{slot: x3d}
	}
	if src, ok := matchReshapeStep(g, xp, xCur); ok {
		if in, ok3 := lift3DActivation(g, src, at, rows, k, append(xPre, xp)); ok3 {
			return in
		}
	}
	if flatX, ok := g.matchTransparentStep(xp.op, xCur, peelShapeOps); ok && metaMatches(g.meta(flatX), []int64{rows, k}, "bfloat16") {
		nodes := append(xPre, xp)
		if lifted, m, topK, sNodes, okS := peelSharedOrPerExpert2D(g, flatX, at, rows, k); okS {
			return bf16MatvecInput{slot: lifted, hasShape: true, m: m, topK: topK, nodes: append(nodes, sNodes...)}
		}
		return bf16MatvecInput{slot: flatX, flat2D: true, nodes: nodes}
	}
	return bf16MatvecInput{slot: x3d}
}

func lift3DActivation(g *ssaGraph, src uint32, at *ssaNode, rows, k int64, nodes []*ssaNode) (bf16MatvecInput, bool) {
	if !validSlotMeta(g.meta(src), 3) || g.meta(src).GetDtype() != "bfloat16" {
		return bf16MatvecInput{}, false
	}
	xs := g.meta(src).GetShape()
	if xs[2] != k || xs[0] < 0 || xs[1] <= 0 || rows%xs[1] != 0 || rows/xs[1] != xs[0] {
		return bf16MatvecInput{}, false
	}
	if x2d, bNodes, okB := peelBroadcast3DTo2D(g, src, at, xs[0], xs[1], k); okB {
		return bf16MatvecInput{slot: x2d, hasShape: true, m: xs[0], topK: xs[1], nodes: append(nodes, bNodes...)}, true
	}
	return bf16MatvecInput{slot: src, hasShape: true, m: xs[0], topK: xs[1], nodes: nodes}, true
}

func peelSharedOrPerExpert2D(g *ssaGraph, flatX uint32, at *ssaNode, rows, k int64) (uint32, int64, int64, []*ssaNode, bool) {
	cur, pre := g.stripTransparent(flatX, at, peelCopies)
	p := g.producer(cur)
	if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 {
		return 0, 0, 0, nil, false
	}
	switch p.op.GetOp() {
	case "aten.repeat_interleave.self_int":
		a, ok := bindOp(p.op, "aten.repeat_interleave.self_int", 0, "self", "repeats", "dim", "output_size")
		if !ok {
			return 0, 0, 0, nil, false
		}
		src, okS := argSlot(a[0])
		rep, okR := argInt(a[1])
		dim, okD := argNormDim(a[2], 2)
		sm := g.meta(src)
		if !okS || !okR || !okD || rep <= 0 || dim != 0 || (!isNoneArg(a[3]) && !argIntEq(a[3], rows)) ||
			!validSlotMeta(sm, 2) || sm.GetDtype() != "bfloat16" || sm.GetShape()[1] != k || rows%rep != 0 || rows/rep != sm.GetShape()[0] {
			return 0, 0, 0, nil, false
		}
		return src, sm.GetShape()[0], rep, append(pre, p), true
	case "aten.expand.default":
		if src, ok := g.matchTransparentStep(p.op, cur, peelShapeOps); ok && rows > 0 && metaMatches(g.meta(src), []int64{1, k}, "bfloat16") {
			return src, 1, rows, append(pre, p), true
		}
	case "aten.repeat.default":
		if a, ok := bindOp(p.op, "aten.repeat.default", 0, "self", "repeats"); ok && rows > 0 {
			if src, okS := argSlot(a[0]); okS && metaMatches(g.meta(src), []int64{1, k}, "bfloat16") {
				if seq, okSeq := a[1].GetKind().(*pb.OpArg_SequenceVal); okSeq && len(seq.SequenceVal.GetItems()) == 2 &&
					argIntEq(seq.SequenceVal.GetItems()[0], rows) && argIntEq(seq.SequenceVal.GetItems()[1], 1) {
					return src, 1, rows, append(pre, p), true
				}
			}
		}
	case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default", "aten.flatten.using_ints":
		if src, ok := matchReshapeOrFlatten(g, p, cur, 3, 0, 1); ok {
			if in, ok3 := lift3DActivation(g, src, at, rows, k, append(pre, p)); ok3 {
				return in.slot, in.m, in.topK, in.nodes, true
			}
		}
	}
	return 0, 0, 0, nil, false
}

func peelBroadcast3DTo2D(g *ssaGraph, slot3d uint32, at *ssaNode, m, topK, k int64) (uint32, []*ssaNode, bool) {
	cur, pre := g.stripTransparent(slot3d, at, peelCopies)
	expNode := g.producer(cur)
	if !g.noBarrierBetween(expNode, at) || expNode.op.GetOp() != "aten.expand.default" {
		return 0, nil, false
	}
	unsqSlot, ok := g.matchTransparentStep(expNode.op, cur, peelShapeOps)
	if !ok || !metaMatches(g.meta(unsqSlot), []int64{m, 1, k}, "bfloat16") {
		return 0, nil, false
	}
	unsqCur, mid := g.stripTransparent(unsqSlot, at, peelCopies)
	unsqNode := g.producer(unsqCur)
	if !g.noBarrierBetween(unsqNode, at) || unsqNode.op.GetOp() == "aten.expand.default" {
		return 0, nil, false
	}
	x2d, ok := g.matchTransparentStep(unsqNode.op, unsqCur, peelShapeOps)
	if !ok || !metaMatches(g.meta(x2d), []int64{m, k}, "bfloat16") || topK <= 0 {
		return 0, nil, false
	}
	return x2d, slices.Concat(pre, []*ssaNode{expNode}, mid, []*ssaNode{unsqNode}), true
}

func matchReshapeOrFlatten(g *ssaGraph, p *ssaNode, cur uint32, srcRank, wantStart, wantEnd int) (uint32, bool) {
	if src, ok := matchReshapeStep(g, p, cur); ok {
		return src, true
	}
	if p.op.GetOp() != "aten.flatten.using_ints" {
		return 0, false
	}
	a, ok := bindOp(p.op, "aten.flatten.using_ints", 0, "self", "start_dim", "end_dim")
	if !ok {
		return 0, false
	}
	src, okS := argSlot(a[0])
	if !okS || !validSlotMeta(g.meta(src), srcRank) || g.meta(src).GetDtype() != g.meta(cur).GetDtype() {
		return 0, false
	}
	sd, okSD, ed, okED := 0, true, srcRank-1, true
	if a[1] != nil {
		sd, okSD = argNormDim(a[1], srcRank)
	}
	if a[2] != nil {
		ed, okED = argNormDim(a[2], srcRank)
	}
	return src, okSD && okED && sd == wantStart && ed == wantEnd
}

func isInt32To64Cast(src, dst string) bool {
	return (src == "int32" || src == "int64") && (dst == "int32" || dst == "int64") &&
		(src == dst || (src == "int32" && dst == "int64"))
}
