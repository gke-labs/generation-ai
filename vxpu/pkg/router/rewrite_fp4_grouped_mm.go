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
	fp4GroupedMMRuleName  = "fp4_grouped_mm"
	fp4GroupedMMCatalogOp = "vxpu::fp4_grouped_mm"
	fp4GroupedMMWorkerOp  = "vxpu.fp4_grouped_mm.default"
)

// +ssa:rule=fp4_grouped_mm,catalog=vxpu::fp4_grouped_mm,pure=vxpu.fp4_grouped_mm.default,anchor=Op
type fp4GroupedMMMatch struct {
	// Op is the root aten._grouped_mm.default node.
	Op *ssaNode `ssa:"root,op=aten._grouped_mm.default"`
	// X is the 2D activation tensor.
	X uint32 `ssa:"arg=Op.0:self,dtype=$T:fp,rank=2"`
	// Mat2 is the 3D transposed expert weight tensor.
	Mat2 uint32 `ssa:"arg=Op.1:mat2,dtype=$T,rank=3"`
	// Offs is the 1D int32 group end offsets tensor.
	Offs uint32 `ssa:"arg=Op.2:offs,dtype=int32,rank=1"`
	// Out is the 2D grouped matmul output slot.
	Out uint32 `ssa:"out=Op.0,dtype=$T,rank=2"`
	// Trans matches the last-two-dimension transpose of dequantized FP4 weights.
	Trans *fp8TransposeMatch `ssa:"sub=Mat2,optional"`
}

func (m *fp4GroupedMMMatch) rewrite(g *ssaGraph, rw *ssaRewrite) bool {
	if m.Trans == nil {
		return false
	}
	a, ok := bindOp(m.Op.op, "aten._grouped_mm.default", 0, "self", "mat2", "offs", "bias", "out_dtype")
	if !ok || !isNoneArg(a[3]) {
		return false
	}
	xs, ms, om, xd := g.meta(m.X).GetShape(), g.meta(m.Mat2).GetShape(), g.meta(m.Out), g.meta(m.X).GetDtype()
	if xd != "bfloat16" && xd != "float16" {
		return false
	}
	dt, okDT := a[4].GetKind().(*pb.OpArg_DtypeVal)
	e, k, n := ms[0], xs[1], ms[2]
	if (!isNoneArg(a[4]) && (!okDT || canonicalDtype(dt.DtypeVal) != xd)) ||
		e <= 0 || k <= 0 || k%2 != 0 || n <= 0 || ms[1] != k ||
		g.meta(m.Offs).GetShape()[0] != e || !slices.Equal(om.GetShape(), []int64{xs[0], n}) {
		return false
	}
	w, s, luts, dNodes, okD := matchFP4Dequant(g, m.Trans.Src, m.Op)
	if !okD {
		return false
	}
	wm, sm := g.meta(w), g.meta(s)
	ws, ss := wm.GetShape(), sm.GetShape()
	if !validSlotMeta(wm, 3) || !isFP4WeightDtype(wm.GetDtype()) || ws[0] != e || ws[1] != n || ws[2] != k/2 ||
		!validSlotMeta(sm, 3) || !isFP4ScaleDtype(sm.GetDtype()) || ss[0] != e || ss[1] != n || ss[2] <= 0 || k%ss[2] != 0 ||
		isMutatedPath(g, append([]uint32{w, s}, luts...)) {
		return false
	}
	rw.matched = append(rw.matched, dNodes...)
	rw.replaceSlot(m.Out, rw.emit(&pb.FunctionOp{
		Op: fp4GroupedMMWorkerOp,
		Args: []*pb.OpArg{
			opSlotArg(m.X), opSlotArg(w), opSlotArg(s), opSlotArg(m.Offs),
		},
		ProvenanceId: firstProvenance(rw.matched...),
	}, om)[0])
	return true
}
