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
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const testTPAttentionDSL = `
	%x: f32[6, 8]
	bound %wq: f32[16, 8]
	bound %wk: f32[8, 8]
	bound %wv: f32[8, 8]
	bound %wo: f32[8, 16]
	%wqt: f32[8, 16] = aten.t.default(%wq)
	%q2: f32[6, 16] = aten.mm.default(%x, %wqt)
	%q4: f32[2, 3, 8, 2] = aten.view.default(%q2, [2, 3, 8, 2])
	%q: f32[2, 8, 3, 2] = aten.transpose.int(%q4, 1, 2)
	%wkt: f32[8, 8] = aten.t.default(%wk)
	%k2: f32[6, 8] = aten.mm.default(%x, %wkt)
	%k4: f32[2, 3, 4, 2] = aten.view.default(%k2, [2, 3, 4, 2])
	%k: f32[2, 4, 3, 2] = aten.transpose.int(%k4, 1, 2)
	%wvt: f32[8, 8] = aten.t.default(%wv)
	%v2: f32[6, 8] = aten.mm.default(%x, %wvt)
	%v4: f32[2, 3, 4, 2] = aten.view.default(%v2, [2, 3, 4, 2])
	%v: f32[2, 4, 3, 2] = aten.transpose.int(%v4, 1, 2)
	%a: f32[2, 8, 3, 2] = aten.scaled_dot_product_attention.default(%q, %k, %v, enable_gqa=true)
	%at: f32[2, 3, 8, 2] = aten.transpose.int(%a, 1, 2)
	%ac: f32[2, 3, 8, 2] = aten.contiguous.default(%at)
	%a2: f32[6, 16] = aten.view.default(%ac, [6, 16])
	%wot: f32[16, 8] = aten.t.default(%wo)
	%out: f32[6, 8] = aten.mm.default(%a2, %wot)
	return %out`

func sliceTensorDim(src testTensor, dim, rank, worldSize int) testTensor {
	outer, _ := shapeNumel(src.shape[:dim])
	inner, _ := shapeNumel(src.shape[dim+1:])
	dimSz, chunk, shape := src.shape[dim], src.shape[dim]/int64(worldSize), slices.Clone(src.shape)
	shape[dim] = chunk
	out := make([]float64, outer*chunk*inner)
	for o := range outer {
		off := (o*dimSz + int64(rank)*chunk) * inner
		copy(out[o*chunk*inner:(o+1)*chunk*inner], src.data[off:off+chunk*inner])
	}
	return testTensor{shape: shape, data: out}
}

func sliceTensorSpec(src testTensor, spec WeightShardSpec, rank, worldSize int) testTensor {
	if !spec.Sharded {
		return src
	}
	if !spec.SplitHalves {
		return sliceTensorDim(src, spec.Dim, rank, worldSize)
	}
	dim := spec.Dim
	outer, _ := shapeNumel(src.shape[:dim])
	inner, _ := shapeNumel(src.shape[dim+1:])
	dimSz, half := src.shape[dim], src.shape[dim]/2
	halfChunk := half / int64(worldSize)
	shape := slices.Clone(src.shape)
	shape[dim] = 2 * halfChunk
	out := make([]float64, outer*2*halfChunk*inner)
	for o := range outer {
		dstOff := o * 2 * halfChunk * inner
		gOff := (o*dimSz + int64(rank)*halfChunk) * inner
		uOff := (o*dimSz + half + int64(rank)*halfChunk) * inner
		copy(out[dstOff:dstOff+halfChunk*inner], src.data[gOff:gOff+halfChunk*inner])
		copy(out[dstOff+halfChunk*inner:dstOff+2*halfChunk*inner], src.data[uOff:uOff+halfChunk*inner])
	}
	return testTensor{shape: shape, data: out}
}

func evalIndexedMatvec(x, w, idx testTensor, scale *testTensor) testTensor {
	m, topK, n := idx.shape[0], idx.shape[1], w.shape[1]
	k := w.shape[2]
	var blockSize, numBlocks int64
	if scale != nil {
		k = w.shape[2] * 2
		numBlocks = scale.shape[2]
		blockSize = k / numBlocks
	}
	out := make([]float64, m*topK*n)
	xIs3D := len(x.shape) == 3
	for mi := range m {
		for ki := range topK {
			e := int64(idx.data[mi*topK+ki])
			xBase := mi * k
			if xIs3D {
				xBase = (mi*topK + ki) * k
			}
			for ni := range n {
				acc := 0.0
				if scale == nil {
					wBase := (e*n + ni) * k
					for ci := range k {
						acc += x.data[xBase+ci] * w.data[wBase+ci]
					}
				} else {
					wBase := (e*n + ni) * (k / 2)
					sBase := (e*n + ni) * numBlocks
					for bi := range k / 2 {
						b := uint8(int64(w.data[wBase+bi]) & 0xff)
						c0, c1 := bi*2, bi*2+1
						acc += x.data[xBase+c0] * fp4E2M1LUT[b&0x0f] * scale.data[sBase+c0/blockSize]
						acc += x.data[xBase+c1] * fp4E2M1LUT[(b>>4)&0x0f] * scale.data[sBase+c1/blockSize]
					}
				}
				out[(mi*topK+ki)*n+ni] = acc
			}
		}
	}
	return testTensor{shape: []int64{m, topK, n}, data: out}
}

func evalFP4GroupedMM(x, w, scale, offs testTensor) testTensor {
	m, k := x.shape[0], x.shape[1]
	e, n, kHalf := w.shape[0], w.shape[1], w.shape[2]
	numBlocks := scale.shape[2]
	blockSize := k / numBlocks
	out := make([]float64, m*n)
	prev := int64(0)
	for ei := range e {
		end := min(max(int64(offs.data[ei]), prev), m)
		for mi := prev; mi < end; mi++ {
			xBase := mi * k
			for ni := range n {
				wBase := (ei*n + ni) * kHalf
				sBase := (ei*n + ni) * numBlocks
				acc := 0.0
				for bi := range kHalf {
					b := uint8(int64(w.data[wBase+bi]) & 0xff)
					c0, c1 := bi*2, bi*2+1
					acc += x.data[xBase+c0] * fp4E2M1LUT[b&0x0f] * scale.data[sBase+c0/blockSize]
					acc += x.data[xBase+c1] * fp4E2M1LUT[(b>>4)&0x0f] * scale.data[sBase+c1/blockSize]
				}
				out[mi*n+ni] = acc
			}
		}
		prev = end
	}
	return testTensor{shape: []int64{m, n}, data: out}
}

func evalFP8BlockGroupedMM(x, w, scale, offs testTensor, blockN, blockK int64) testTensor {
	m, k := x.shape[0], x.shape[1]
	e, n := w.shape[0], w.shape[1]
	sN, sK := scale.shape[1], scale.shape[2]
	out := make([]float64, m*n)
	prev := int64(0)
	for ei := range e {
		end := min(max(int64(offs.data[ei]), prev), m)
		for mi := prev; mi < end; mi++ {
			xBase := mi * k
			for ni := range n {
				wBase := (ei*n + ni) * k
				sRow := (ei*sN + ni/blockN) * sK
				acc := 0.0
				for ci := range k {
					acc += x.data[xBase+ci] * w.data[wBase+ci] * scale.data[sRow+ci/blockK]
				}
				out[mi*n+ni] = acc
			}
		}
		prev = end
	}
	return testTensor{shape: []int64{m, n}, data: out}
}

func evalFP8BlockLinear(x, w, scale testTensor, bias *testTensor, blockN, blockK int64) testTensor {
	n, k, sK := w.shape[0], w.shape[1], scale.shape[1]
	rows, _ := shapeNumel(x.shape[:len(x.shape)-1])
	out := make([]float64, rows*n)
	for r := range rows {
		xBase := r * k
		for ni := range n {
			wBase, sRow, acc := ni*k, (ni/blockN)*sK, 0.0
			for ci := range k {
				acc += x.data[xBase+ci] * w.data[wBase+ci] * scale.data[sRow+ci/blockK]
			}
			if bias != nil {
				acc += bias.data[ni]
			}
			out[r*n+ni] = acc
		}
	}
	return testTensor{shape: append(slices.Clone(x.shape[:len(x.shape)-1]), n), data: out}
}

func evalIndexSelectDim0(src, idx testTensor) testTensor {
	rowLen, _ := shapeNumel(src.shape[1:])
	shape := slices.Clone(src.shape)
	shape[0] = int64(len(idx.data))
	buf := make([]float64, shape[0]*rowLen)
	for i, idxf := range idx.data {
		row := int64(idxf)
		copy(buf[int64(i)*rowLen:(int64(i)+1)*rowLen], src.data[row*rowLen:(row+1)*rowLen])
	}
	return testTensor{shape: shape, data: buf}
}

func evalChunk2(src testTensor, dim int) (testTensor, testTensor) {
	outer, _ := shapeNumel(src.shape[:dim])
	inner, _ := shapeNumel(src.shape[dim+1:])
	dimSz, half := src.shape[dim], src.shape[dim]/2
	shape := slices.Clone(src.shape)
	shape[dim] = half
	a, b := make([]float64, outer*half*inner), make([]float64, outer*half*inner)
	for o := range outer {
		off := o * dimSz * inner
		copy(a[o*half*inner:(o+1)*half*inner], src.data[off:off+half*inner])
		copy(b[o*half*inner:(o+1)*half*inner], src.data[off+half*inner:off+dimSz*inner])
	}
	return testTensor{shape: shape, data: a}, testTensor{shape: slices.Clone(shape), data: b}
}

func evalClamp(op *pb.FunctionOp, src testTensor) testTensor {
	minV, maxV := math.Inf(-1), math.Inf(1)
	args := op.GetArgs()
	switch op.GetOp() {
	case "aten.clamp.default":
		if len(args) >= 2 && !isNoneArg(args[1]) {
			minV = evalFloatArg(args[1])
		}
		if len(args) >= 3 && !isNoneArg(args[2]) {
			maxV = evalFloatArg(args[2])
		}
		for _, kw := range op.GetKwargs() {
			if kw.GetName() == "min" && !isNoneArg(kw.GetValue()) {
				minV = evalFloatArg(kw.GetValue())
			}
			if kw.GetName() == "max" && !isNoneArg(kw.GetValue()) {
				maxV = evalFloatArg(kw.GetValue())
			}
		}
	case "aten.clamp_min.default":
		minV = evalFloatArg(args[1])
	case "aten.clamp_max.default":
		maxV = evalFloatArg(args[1])
	}
	buf := make([]float64, len(src.data))
	for i, v := range src.data {
		buf[i] = min(max(v, minV), maxV)
	}
	return testTensor{shape: slices.Clone(src.shape), data: buf}
}

func evalSDPA(q, k, v testTensor) testTensor {
	bsz, hq, sq, d, hk, sk := q.shape[0], q.shape[1], q.shape[2], q.shape[3], k.shape[1], k.shape[2]
	scale, out := 1.0/math.Sqrt(float64(d)), make([]float64, len(q.data))
	for b := range bsz {
		for h := range hq {
			kh := h / (hq / hk)
			for i := range sq {
				scores, maxS, sumE, qOff := make([]float64, sk), math.Inf(-1), 0.0, ((b*hq+h)*sq+i)*d
				for j := range sk {
					s := 0.0
					for c := range d {
						s += q.data[qOff+c] * k.data[((b*hk+kh)*sk+j)*d+c]
					}
					scores[j], maxS = s*scale, max(maxS, s*scale)
				}
				for j := range sk {
					scores[j] = math.Exp(scores[j] - maxS)
					sumE += scores[j]
				}
				for j := range sk {
					for c := range d {
						out[qOff+c] += (scores[j] / sumE) * v.data[((b*hk+kh)*sk+j)*d+c]
					}
				}
			}
		}
	}
	return testTensor{shape: slices.Clone(q.shape), data: out}
}

func evalTPMultiRank(t *testing.T, reqs []*pb.DefineFunctionRequest, rankInputs [][]testTensor) [][]testTensor {
	t.Helper()
	slots := make([][]testTensor, len(reqs))
	for r, in := range rankInputs {
		slots[r] = slices.Clone(in)
	}
	for opIdx, op0 := range reqs[0].GetOps() {
		if wl0 := op0.GetWhileLoop(); wl0 != nil {
			nCarried := len(wl0.GetCarriedSlots())
			carried, inv := make([][]testTensor, len(reqs)), make([][]testTensor, len(reqs))
			condReqs, bodyReqs := make([]*pb.DefineFunctionRequest, len(reqs)), make([]*pb.DefineFunctionRequest, len(reqs))
			for r, req := range reqs {
				wl := req.GetOps()[opIdx].GetWhileLoop()
				for _, s := range wl.GetCarriedSlots() {
					carried[r] = append(carried[r], slots[r][s])
				}
				for _, s := range wl.GetInvariantSlots() {
					inv[r] = append(inv[r], slots[r][s])
				}
				c, b := wl.GetCond(), wl.GetBody()
				condReqs[r] = &pb.DefineFunctionRequest{NumInputs: c.GetNumInputs(), Ops: c.GetOps(), OutputSlots: c.GetOutputSlots(), SlotMeta: c.GetSlotMeta()}
				bodyReqs[r] = &pb.DefineFunctionRequest{NumInputs: b.GetNumInputs(), Ops: b.GetOps(), OutputSlots: b.GetOutputSlots(), SlotMeta: b.GetSlotMeta()}
			}
			for {
				loopIn := make([][]testTensor, len(reqs))
				for r := range reqs {
					loopIn[r] = append(slices.Clone(carried[r]), inv[r]...)
				}
				if condOut := evalTPMultiRank(t, condReqs, loopIn); condOut[0][0].data[0] == 0 {
					break
				}
				carried = evalTPMultiRank(t, bodyReqs, loopIn)
			}
			for r := range reqs {
				if len(carried[r]) != nCarried {
					t.Fatalf("rank %d while_loop returned %d carried outputs, want %d", r, len(carried[r]), nCarried)
				}
				slots[r] = append(slots[r], carried[r]...)
			}
			continue
		}
		if op0.GetOp() == TPAllReduceSumOp {
			s := op0.GetArgs()[0].GetValueSlot()
			sum := make([]float64, len(slots[0][s].data))
			for r := range slots {
				for j, v := range slots[r][s].data {
					sum[j] += v
				}
			}
			for r := range slots {
				slots[r] = append(slots[r], testTensor{shape: slices.Clone(slots[0][s].shape), data: slices.Clone(sum)})
			}
			continue
		}
		if op0.GetOp() == TPAllGatherOp {
			s := op0.GetArgs()[0].GetValueSlot()
			src0 := slots[0][s]
			dim := len(src0.shape) - 1
			if len(op0.GetArgs()) >= 2 {
				var ok bool
				if dim, ok = argNormDim(op0.GetArgs()[1], len(src0.shape)); !ok {
					t.Fatalf("invalid %s dim arg %v", TPAllGatherOp, op0.GetArgs()[1])
				}
			}
			outer, _ := shapeNumel(src0.shape[:dim])
			inner, _ := shapeNumel(src0.shape[dim:])
			outShape := slices.Clone(src0.shape)
			outShape[dim] *= int64(len(slots))
			outData := make([]float64, 0, int(outer*inner)*len(slots))
			for o := range int(outer) {
				off := o * int(inner)
				for r := range slots {
					outData = append(outData, slots[r][s].data[off:off+int(inner)]...)
				}
			}
			for r := range slots {
				slots[r] = append(slots[r], testTensor{shape: slices.Clone(outShape), data: slices.Clone(outData)})
			}
			continue
		}
		for r, req := range reqs {
			op, args := req.GetOps()[opIdx], req.GetOps()[opIdx].GetArgs()
			if op.GetOp() == "aten.chunk.default" {
				src := slots[r][args[0].GetValueSlot()]
				dim := 0
				if len(args) >= 3 && !isNoneArg(args[2]) {
					dim, _ = argNormDim(args[2], len(src.shape))
				}
				a, b := evalChunk2(src, dim)
				slots[r] = append(slots[r], a, b)
				continue
			}
			if op.GetOp() == "aten.split.Tensor" {
				b, ok := bindOp(op, "aten.split.Tensor", 2, "self", "split_size", "dim")
				if !ok {
					t.Fatalf("unexpected aten.split.Tensor op %+v", op)
				}
				src := slots[r][b[0].GetValueSlot()]
				splitSize, okSz := argInt(b[1])
				dim, okD := optNormDim(b[2], len(src.shape))
				if !okSz || !okD || splitSize*2 != src.shape[dim] {
					t.Fatalf("invalid aten.split.Tensor split_size=%d dim=%d for shape %v", splitSize, dim, src.shape)
				}
				a, bOut := evalChunk2(src, dim)
				slots[r] = append(slots[r], a, bOut)
				continue
			}
			if op.GetOp() == "aten.max.dim" {
				b, ok := bindOp(op, "aten.max.dim", 2, "self", "dim", "keepdim")
				if !ok {
					t.Fatalf("unexpected aten.max.dim op %+v", op)
				}
				src := slots[r][b[0].GetValueSlot()]
				cols := int(src.shape[len(src.shape)-1])
				rows := len(src.data) / cols
				vals, idxs := make([]float64, rows), make([]float64, rows)
				for row := range rows {
					bestIdx, bestVal := 0, src.data[row*cols]
					for c := 1; c < cols; c++ {
						if v := src.data[row*cols+c]; v > bestVal {
							bestIdx, bestVal = c, v
						}
					}
					vals[row], idxs[row] = bestVal, float64(bestIdx)
				}
				outShape := slices.Clone(src.shape[:len(src.shape)-1])
				if b[2] != nil && b[2].GetBoolVal() {
					outShape = append(outShape, 1)
				}
				slots[r] = append(slots[r],
					testTensor{shape: slices.Clone(outShape), data: vals},
					testTensor{shape: slices.Clone(outShape), data: idxs},
				)
				continue
			}
			if outs, ok := evalCSA2Op(t, op, slots[r]); ok {
				slots[r] = append(slots[r], outs...)
				continue
			}
			var out testTensor
			switch {
			case op.GetOp() == bf16IndexedMatvecWorkerOp:
				out = evalIndexedMatvec(slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], slots[r][args[2].GetValueSlot()], nil)
			case op.GetOp() == fp4IndexedMatvecWorkerOp:
				sc := slots[r][args[2].GetValueSlot()]
				out = evalIndexedMatvec(slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], slots[r][args[3].GetValueSlot()], &sc)
			case op.GetOp() == fp4GroupedMMWorkerOp:
				out = evalFP4GroupedMM(slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], slots[r][args[2].GetValueSlot()], slots[r][args[3].GetValueSlot()])
			case op.GetOp() == fp8BlockGroupedMMWorkerOp:
				b, _ := bindOp(op, fp8BlockGroupedMMWorkerOp, 0, "x", "weight", "weight_scale_inv", "offs", "block_n", "block_k", "transpose_b")
				bn, _ := argInt(b[4])
				bk, _ := argInt(b[5])
				out = evalFP8BlockGroupedMM(slots[r][b[0].GetValueSlot()], slots[r][b[1].GetValueSlot()], slots[r][b[2].GetValueSlot()], slots[r][b[3].GetValueSlot()], bn, bk)
			case op.GetOp() == fp8BlockLinearWorkerOp:
				b, _ := bindOp(op, fp8BlockLinearWorkerOp, 0, "x", "weight", "weight_scale_inv", "bias", "block_n", "block_k")
				bn, bk := int64(128), int64(128)
				if b[4] != nil && !isNoneArg(b[4]) {
					bn, _ = argInt(b[4])
				}
				if b[5] != nil && !isNoneArg(b[5]) {
					bk, _ = argInt(b[5])
				}
				var bias *testTensor
				if b[3] != nil && !isNoneArg(b[3]) {
					bv := slots[r][b[3].GetValueSlot()]
					bias = &bv
				}
				out = evalFP8BlockLinear(slots[r][b[0].GetValueSlot()], slots[r][b[1].GetValueSlot()], slots[r][b[2].GetValueSlot()], bias, bn, bk)
			case op.GetOp() == "aten.index_select.default":
				out = evalIndexSelectDim0(slots[r][args[0].GetValueSlot()], slots[r][args[2].GetValueSlot()])
			case op.GetOp() == "aten.embedding.default":
				w, idx := slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()]
				cols := int(w.shape[1])
				buf := make([]float64, len(idx.data)*cols)
				for i, id := range idx.data {
					row := int(id)
					copy(buf[i*cols:(i+1)*cols], w.data[row*cols:(row+1)*cols])
				}
				out = testTensor{shape: append(slices.Clone(idx.shape), w.shape[1]), data: buf}
			case op.GetOp() == "aten.argmax.default":
				b, ok := bindOp(op, "aten.argmax.default", 0, "self", "dim", "keepdim")
				if !ok {
					t.Fatalf("unexpected aten.argmax.default op %+v", op)
				}
				src := slots[r][b[0].GetValueSlot()]
				cols := int(src.shape[len(src.shape)-1])
				rows := len(src.data) / cols
				buf := make([]float64, rows)
				for row := range rows {
					bestIdx, bestVal := 0, src.data[row*cols]
					for c := 1; c < cols; c++ {
						if v := src.data[row*cols+c]; v > bestVal {
							bestIdx, bestVal = c, v
						}
					}
					buf[row] = float64(bestIdx)
				}
				outShape := slices.Clone(src.shape[:len(src.shape)-1])
				if b[2] != nil && b[2].GetBoolVal() {
					outShape = append(outShape, 1)
				}
				out = testTensor{shape: outShape, data: buf}
			case op.GetOp() == "aten.gather.default":
				b, ok := bindOp(op, "aten.gather.default", 0, "self", "dim", "index")
				if !ok {
					t.Fatalf("unexpected aten.gather.default op %+v", op)
				}
				src, idx := slots[r][b[0].GetValueSlot()], slots[r][b[2].GetValueSlot()]
				srcCols, idxCols := int(src.shape[len(src.shape)-1]), int(idx.shape[len(idx.shape)-1])
				rows := len(idx.data) / idxCols
				buf := make([]float64, len(idx.data))
				for row := range rows {
					for c := range idxCols {
						buf[row*idxCols+c] = src.data[row*srcCols+int(idx.data[row*idxCols+c])]
					}
				}
				out = testTensor{shape: slices.Clone(idx.shape), data: buf}
			case op.GetOp() == "aten.clamp.default" || op.GetOp() == "aten.clamp_min.default" || op.GetOp() == "aten.clamp_max.default":
				out = evalClamp(op, slots[r][args[0].GetValueSlot()])
			case op.GetOp() == "aten.to.dtype" || op.GetOp() == "aten._to_copy.default":
				src := slots[r][args[0].GetValueSlot()]
				out = testTensor{shape: slices.Clone(src.shape), data: slices.Clone(src.data)}
			case op.GetOp() == "aten.lt.Scalar":
				v := 0.0
				if slots[r][args[0].GetValueSlot()].data[0] < evalFloatArg(args[1]) {
					v = 1.0
				}
				out = testTensor{data: []float64{v}}
			case op.GetOp() == "aten.add.Scalar":
				src, delta := slots[r][args[0].GetValueSlot()], evalFloatArg(args[1])
				buf := make([]float64, len(src.data))
				for i, x := range src.data {
					buf[i] = x + delta
				}
				out = testTensor{shape: slices.Clone(src.shape), data: buf}
			case op.GetOp() == "aten.scaled_dot_product_attention.default":
				out = evalSDPA(slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], slots[r][args[2].GetValueSlot()])
			default:
				out = evalTestGraph(t, &pb.DefineFunctionRequest{
					NumInputs: uint32(len(slots[r])), Ops: []*pb.FunctionOp{op},
					OutputSlots: []uint32{uint32(len(slots[r]))}, SlotMeta: req.GetSlotMeta()[:len(slots[r])+1],
				}, slots[r])[0]
			}
			slots[r] = append(slots[r], out)
		}
	}
	outs := make([][]testTensor, len(reqs))
	for r, req := range reqs {
		for _, s := range req.GetOutputSlots() {
			outs[r] = append(outs[r], slots[r][s])
		}
	}
	return outs
}

func assertTPPlanEquiv(t *testing.T, req *pb.DefineFunctionRequest, worldSize int, fullInputs []testTensor) *TPShardedPlan {
	t.Helper()
	orig := proto.CloneOf(req)
	plan, err := ShardDefineFunctionTP(req, worldSize)
	if err != nil || !proto.Equal(req, orig) {
		t.Fatalf("ShardDefineFunctionTP(ws=%d) err=%v mutated=%v", worldSize, err, !proto.Equal(req, orig))
	}
	want := evalTPMultiRank(t, []*pb.DefineFunctionRequest{orig}, [][]testTensor{fullInputs})[0]
	rankInputs, dyn := make([][]testTensor, worldSize), int(req.GetNumInputs())
	for r := range worldSize {
		rankInputs[r] = slices.Clone(fullInputs)
		for bi, spec := range plan.WeightShards {
			if spec.Sharded {
				rankInputs[r][dyn+bi] = sliceTensorSpec(fullInputs[dyn+bi], spec, r, worldSize)
			}
			if !slices.Equal(rankInputs[r][dyn+bi].shape, spec.RankShapes[r]) {
				t.Fatalf("weight[%d] rank %d shape=%v, manifest=%v", bi, r, rankInputs[r][dyn+bi].shape, spec.RankShapes[r])
			}
		}
	}
	for r, got := range evalTPMultiRank(t, plan.RankRequests, rankInputs) {
		for i := range want {
			if !slices.Equal(got[i].shape, want[i].shape) {
				t.Fatalf("rank %d out[%d] shape=%v, want %v", r, i, got[i].shape, want[i].shape)
			}
			for j, w := range want[i].data {
				if diff := math.Abs(got[i].data[j] - w); math.IsNaN(diff) || diff > 1e-11*max(1, math.Abs(w)) {
					t.Fatalf("rank %d out[%d][%d]=%g, want %g", r, i, j, got[i].data[j], w)
				}
			}
		}
	}
	return plan
}

func makeGraphInputs(req *pb.DefineFunctionRequest) []testTensor {
	inputs := make([]testTensor, int(req.GetNumInputs())+len(req.GetBoundInputHandles()))
	for i := range inputs {
		inputs[i] = makeTestTensor(float64(i+1)*1.3, req.GetSlotMeta()[i].GetShape()...)
	}
	return inputs
}

func TestShardDefineFunctionTP_SwiGLUMLP(t *testing.T) {
	req := parseATenGraph(t, `%x: f32[4, 6]
		bound %wg: f32[8, 6]
		bound %wu: f32[8, 6]
		bound %wd: f32[6, 8]
		%wgt: f32[6, 8] = aten.t.default(%wg)
		%gate: f32[4, 8] = aten.mm.default(%x, %wgt)
		%wut: f32[6, 8] = aten.t.default(%wu)
		%up: f32[4, 8] = aten.mm.default(%x, %wut)
		%act: f32[4, 8] = aten.silu.default(%gate)
		%mid: f32[4, 8] = aten.mul.Tensor(%act, %up)
		%wdt: f32[8, 6] = aten.t.default(%wd)
		%out: f32[4, 6] = aten.mm.default(%mid, %wdt)
		return %out`)
	inputs := makeGraphInputs(req)
	for _, ws := range []int{2, 4} {
		p := assertTPPlanEquiv(t, req, ws, inputs)
		if p.ShardedBlocks != 1 || !slices.Contains(opNamesOf(p.RankRequests[0]), TPAllReduceSumOp) ||
			!p.WeightShards[0].Sharded || p.WeightShards[0].Dim != 0 || !p.WeightShards[1].Sharded || p.WeightShards[1].Dim != 0 ||
			!p.WeightShards[2].Sharded || p.WeightShards[2].Dim != 1 {
			t.Fatalf("ws=%d unexpected plan: blocks=%d shards=%+v", ws, p.ShardedBlocks, p.WeightShards)
		}
	}
}

func TestShardDefineFunctionTP_BiasedAddMM(t *testing.T) {
	req := parseATenGraph(t, `%x: f32[3, 6]
		bound %wu: f32[8, 6]
		bound %bu: f32[8]
		bound %wd: f32[6, 8]
		bound %bd: f32[6]
		%wut: f32[6, 8] = aten.t.default(%wu)
		%up: f32[3, 8] = aten.addmm.default(%bu, %x, %wut)
		%act: f32[3, 8] = aten.silu.default(%up)
		%wdt: f32[8, 6] = aten.t.default(%wd)
		%out: f32[3, 6] = aten.addmm.default(%bd, %act, %wdt)
		return %out`)
	kwReq := proto.CloneOf(req)
	for _, op := range kwReq.GetOps() {
		if op.GetOp() == "aten.addmm.default" {
			op.Kwargs, op.Args = []*pb.NamedOpArg{kwArg("self", op.Args[0]), kwArg("mat1", op.Args[1]), kwArg("mat2", op.Args[2])}, nil
		}
	}
	inputs := makeGraphInputs(req)
	for i := range inputs[4].data {
		inputs[4].data[i] += 10.0
	}
	for _, ws := range []int{2, 4} {
		p := assertTPPlanEquiv(t, req, ws, inputs)
		if !p.WeightShards[1].Sharded || p.WeightShards[1].Dim != 0 || p.WeightShards[3].Sharded {
			t.Fatalf("ws=%d unexpected bias shard specs: %+v", ws, p.WeightShards)
		}
		if kwPlan, err := ShardDefineFunctionTP(kwReq, ws); err != nil || !slices.Equal(opNamesOf(kwPlan.RankRequests[0]), opNamesOf(p.RankRequests[0])) {
			t.Fatalf("ws=%d keyword-only addmm failed: err=%v", ws, err)
		}
	}
}

func TestShardDefineFunctionTP_AttentionGQA(t *testing.T) {
	req := parseATenGraph(t, testTPAttentionDSL)
	inputs := makeGraphInputs(req)
	for _, ws := range []int{2, 4} {
		if p := assertTPPlanEquiv(t, req, ws, inputs); p.ShardedBlocks != 1 || p.WeightShards[3].Dim != 1 {
			t.Fatalf("ws=%d unexpected attention plan: blocks=%d wo=%+v", ws, p.ShardedBlocks, p.WeightShards[3])
		}
	}
}

func TestShardDefineFunctionTP_FailClosed(t *testing.T) {
	mlp := func(h int, extra, mid, inDown, ret string) *pb.DefineFunctionRequest {
		return parseATenGraph(t, fmt.Sprintf(`%%x: f32[4, 6]
			bound %%wu: f32[%d, 6]
			%s
			bound %%wd: f32[6, %d]
			%%wut: f32[6, %d] = aten.t.default(%%wu)
			%%up: f32[4, %d] = aten.mm.default(%%x, %%wut)
			%s
			%%wdt: f32[%d, 6] = aten.t.default(%%wd)
			%%out: f32[4, 6] = aten.mm.default(%s, %%wdt)
			return %s`, h, extra, h, h, h, mid, h, inDown, ret))
	}
	sdpaDrop := parseATenGraph(t, testTPAttentionDSL)
	for _, op := range sdpaDrop.GetOps() {
		if op.GetOp() == "aten.scaled_dot_product_attention.default" {
			op.Kwargs = append(op.Kwargs, kwArg("dropout_p", fltArg(0.1)))
		}
	}
	for _, tc := range []struct {
		name string
		ws   int
		req  *pb.DefineFunctionRequest
	}{
		{"non_divisible_hidden", 2, mlp(7, "", "", "%up", "%out")},
		{"world_size_1", 1, parseATenGraph(t, testTPAttentionDSL)},
		{"unsafe_rmsnorm", 2, mlp(8, "bound %nw: f32[8]", "%n: f32[4, 8] = aten.rms_norm.default(%up, [8], weight=%nw, eps=1e-6)", "%n", "%out")},
		{"escaping_output", 2, mlp(8, "", "", "%up", "%up, %out")},
		{"sdpa_nonzero_dropout", 2, sdpaDrop},
	} {
		if _, err := ShardDefineFunctionTP(tc.req, tc.ws); err == nil {
			t.Errorf("%s: expected error, got nil", tc.name)
		}
	}
}

func wrapTPWhileLoop(block *pb.DefineFunctionRequest, iters int64, includePrefill bool) *pb.DefineFunctionRequest {
	nDyn, nBound := int(block.GetNumInputs()), len(block.GetBoundInputHandles())
	nIn := nDyn + nBound
	stepMeta := &pb.SlotMeta{Dtype: "int64"}
	inMetas := append([]*pb.SlotMeta{stepMeta}, block.GetSlotMeta()[:nIn]...)
	shift := func(inDelta, opDelta uint32) ([]*pb.FunctionOp, []*pb.SlotMeta) {
		ops, metas := make([]*pb.FunctionOp, len(block.GetOps())), make([]*pb.SlotMeta, len(block.GetSlotMeta())-nIn)
		for i, op := range block.GetOps() {
			ops[i] = proto.CloneOf(op)
			visitOpValueSlots(ops[i], func(s *uint32) bool {
				if int(*s) < nIn {
					*s += inDelta
				} else {
					*s += opDelta
				}
				return true
			})
		}
		for i, m := range block.GetSlotMeta()[nIn:] {
			metas[i] = proto.CloneOf(m)
		}
		return ops, metas
	}
	numLoopIn, inv := uint32(1+nIn), make([]uint32, nIn-1)
	for i := range inv {
		inv[i] = uint32(2 + i)
	}
	bodyOps, bodyMetas := shift(1, 2)
	cond := &pb.FunctionSubgraph{
		NumInputs: numLoopIn, Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(iters)}}},
		OutputSlots: []uint32{numLoopIn}, SlotMeta: append(slices.Clone(inMetas), &pb.SlotMeta{Dtype: "bool"}),
	}
	body := &pb.FunctionSubgraph{
		NumInputs: numLoopIn, Ops: append([]*pb.FunctionOp{{Op: "aten.add.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(1)}}}, bodyOps...),
		OutputSlots: []uint32{numLoopIn, block.GetOutputSlots()[0] + 2}, SlotMeta: append(append(slices.Clone(inMetas), proto.CloneOf(stepMeta)), bodyMetas...),
	}
	outerOps, outerMetas, carriedX := []*pb.FunctionOp(nil), slices.Clone(inMetas), uint32(1)
	if includePrefill {
		preOps, preMetas := shift(1, 1)
		outerOps, outerMetas, carriedX = append(outerOps, preOps...), append(outerMetas, preMetas...), block.GetOutputSlots()[0]+1
	}
	wlStart := uint32(len(outerMetas))
	outerOps = append(outerOps, &pb.FunctionOp{WhileLoop: &pb.WhileLoopOp{Cond: cond, Body: body, CarriedSlots: []uint32{0, carriedX}, InvariantSlots: inv}})
	outerMetas = append(outerMetas, proto.CloneOf(stepMeta), proto.CloneOf(block.GetSlotMeta()[0]))
	return &pb.DefineFunctionRequest{
		NumInputs: uint32(1 + nDyn), BoundInputHandles: slices.Clone(block.GetBoundInputHandles()),
		Ops: outerOps, OutputSlots: []uint32{wlStart + 1}, SlotMeta: outerMetas,
	}
}

func makeWhileLoopInputs(req *pb.DefineFunctionRequest) []testTensor {
	inputs := makeGraphInputs(req)
	inputs[0] = testTensor{data: []float64{0}}
	return inputs
}

func TestShardDefineFunctionTP_WhileLoopSwiGLUAndAttention(t *testing.T) {
	swiglu := parseATenGraph(t, `%x: f32[4, 6]
		bound %wg: f32[8, 6]
		bound %wu: f32[8, 6]
		bound %wd: f32[6, 8]
		%wgt: f32[6, 8] = aten.t.default(%wg)
		%gate: f32[4, 8] = aten.mm.default(%x, %wgt)
		%wut: f32[6, 8] = aten.t.default(%wu)
		%up: f32[4, 8] = aten.mm.default(%x, %wut)
		%act: f32[4, 8] = aten.silu.default(%gate)
		%mid: f32[4, 8] = aten.mul.Tensor(%act, %up)
		%wdt: f32[8, 6] = aten.t.default(%wd)
		%out: f32[4, 6] = aten.mm.default(%mid, %wdt)
		return %out`)
	hasAR := func(ops []*pb.FunctionOp) bool {
		return slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool { return op.GetOp() == TPAllReduceSumOp })
	}
	loopSwiGLU := wrapTPWhileLoop(swiglu, 3, false)
	for _, ws := range []int{2, 4} {
		p := assertTPPlanEquiv(t, loopSwiGLU, ws, makeWhileLoopInputs(loopSwiGLU))
		wl := p.RankRequests[0].GetOps()[0].GetWhileLoop()
		body, cond, h := wl.GetBody(), wl.GetCond(), int64(8/ws)
		origCond := loopSwiGLU.GetOps()[0].GetWhileLoop().GetCond()
		if p.ShardedBlocks != 1 || !hasAR(body.GetOps()) || !proto.Equal(cond.GetOps()[0], origCond.GetOps()[0]) ||
			!slices.Equal(body.GetSlotMeta()[1].GetShape(), []int64{4, 6}) || !slices.Equal(body.GetSlotMeta()[2].GetShape(), []int64{h, 6}) ||
			!slices.Equal(body.GetSlotMeta()[4].GetShape(), []int64{6, h}) || !slices.Equal(cond.GetSlotMeta()[2].GetShape(), []int64{h, 6}) ||
			!p.WeightShards[0].Sharded || p.WeightShards[0].Dim != 0 || !p.WeightShards[2].Sharded || p.WeightShards[2].Dim != 1 {
			t.Fatalf("ws=%d unexpected SwiGLU while_loop plan: blocks=%d shards=%+v", ws, p.ShardedBlocks, p.WeightShards)
		}
	}
	loopAttn := wrapTPWhileLoop(parseATenGraph(t, testTPAttentionDSL), 2, false)
	for _, ws := range []int{2, 4} {
		p := assertTPPlanEquiv(t, loopAttn, ws, makeWhileLoopInputs(loopAttn))
		if p.ShardedBlocks != 1 || !hasAR(p.RankRequests[0].GetOps()[0].GetWhileLoop().GetBody().GetOps()) ||
			p.WeightShards[0].Dim != 0 || p.WeightShards[3].Dim != 1 {
			t.Fatalf("ws=%d unexpected attention while_loop plan: blocks=%d shards=%+v", ws, p.ShardedBlocks, p.WeightShards)
		}
	}
	prefillAndLoop := wrapTPWhileLoop(swiglu, 2, true)
	p := assertTPPlanEquiv(t, prefillAndLoop, 2, makeWhileLoopInputs(prefillAndLoop))
	ops := p.RankRequests[0].GetOps()
	if p.ShardedBlocks != 2 || !hasAR(ops) || !hasAR(ops[len(ops)-1].GetWhileLoop().GetBody().GetOps()) {
		t.Fatalf("prefill+loop unexpected plan: blocks=%d", p.ShardedBlocks)
	}
}

func TestShardDefineFunctionTP_WhileLoopConflicts(t *testing.T) {
	sq := parseATenGraph(t, `%x: f32[4, 8]
		bound %w1: f32[8, 8]
		bound %w2: f32[8, 8]
		%w1t: f32[8, 8] = aten.t.default(%w1)
		%up: f32[4, 8] = aten.mm.default(%x, %w1t)
		%act: f32[4, 8] = aten.silu.default(%up)
		%w2t: f32[8, 8] = aten.t.default(%w2)
		%out: f32[4, 8] = aten.mm.default(%act, %w2t)
		return %out`)
	meta8 := &pb.SlotMeta{Shape: []int64{8, 8}, Dtype: "float32"}

	conflictDim := wrapTPWhileLoop(sq, 2, true)
	wlConf := conflictDim.Ops[len(conflictDim.Ops)-1].WhileLoop
	wlConf.InvariantSlots[0], wlConf.InvariantSlots[1] = wlConf.InvariantSlots[1], wlConf.InvariantSlots[0]

	outsideOuter := wrapTPWhileLoop(sq, 2, false)
	outsideOuter.Ops = append(outsideOuter.Ops, &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(2), opSlotArg(2)}})
	outsideOuter.SlotMeta = append(outsideOuter.SlotMeta, proto.CloneOf(meta8))

	condReads := wrapTPWhileLoop(sq, 2, false)
	cond := condReads.Ops[0].WhileLoop.Cond
	cond.Ops = append(cond.Ops, &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(2), opSlotArg(2)}})
	cond.SlotMeta = append(cond.SlotMeta, proto.CloneOf(meta8))

	carriedConflict := wrapTPWhileLoop(sq, 2, true)
	wlCar := carriedConflict.Ops[len(carriedConflict.Ops)-1].WhileLoop
	wlCar.CarriedSlots = append(wlCar.CarriedSlots, 2)
	for _, sub := range []*pb.FunctionSubgraph{wlCar.Cond, wlCar.Body} {
		sub.NumInputs++
		for _, op := range sub.Ops {
			visitOpValueSlots(op, func(s *uint32) bool {
				if *s >= 2 {
					*s++
				}
				return true
			})
		}
		for i := range sub.OutputSlots {
			if sub.OutputSlots[i] >= 2 {
				sub.OutputSlots[i]++
			}
		}
		sub.SlotMeta = slices.Insert(sub.SlotMeta, 2, proto.CloneOf(meta8))
	}
	wlCar.Body.Ops = append(wlCar.Body.Ops, &pb.FunctionOp{Op: "aten.zeros_like.default", Args: []*pb.OpArg{opSlotArg(2)}})
	wlCar.Body.SlotMeta = append(wlCar.Body.SlotMeta, proto.CloneOf(meta8))
	wlCar.Body.OutputSlots = append(wlCar.Body.OutputSlots, uint32(len(wlCar.Body.SlotMeta)-1))
	carriedConflict.SlotMeta = append(carriedConflict.SlotMeta, proto.CloneOf(meta8))

	bodyUnsharded := wrapTPWhileLoop(sq, 2, true)
	wlUnsh := bodyUnsharded.Ops[len(bodyUnsharded.Ops)-1].WhileLoop
	wlUnsh.Body.Ops = []*pb.FunctionOp{
		{Op: "aten.add.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(1)}},
		{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(2), opSlotArg(2)}},
	}
	wlUnsh.Body.SlotMeta = append(wlUnsh.Body.SlotMeta[:4], &pb.SlotMeta{Dtype: "int64"}, proto.CloneOf(meta8))
	wlUnsh.Body.OutputSlots = []uint32{4, 1}

	nonDivBody := wrapTPWhileLoop(parseATenGraph(t, `%x: f32[4, 6]
		bound %wu: f32[7, 6]
		bound %wd: f32[6, 7]
		%wut: f32[6, 7] = aten.t.default(%wu)
		%up: f32[4, 7] = aten.mm.default(%x, %wut)
		%wdt: f32[7, 6] = aten.t.default(%wd)
		%out: f32[4, 6] = aten.mm.default(%up, %wdt)
		return %out`), 2, false)

	specLoop := wrapTPWhileLoop(sq, 2, false)
	specLoop.Ops[0].WhileLoop.Speculation = &pb.WhileLoopSpeculationPlan{MaxDraftDepth: 2}

	for _, tc := range []struct {
		name, wantErr string
		req           *pb.DefineFunctionRequest
	}{
		{"outer_body_conflicting_shard_dim", "conflicting shard dims", conflictDim},
		{"weight_used_outside_block_outer", "used outside sharded block", outsideOuter},
		{"cond_reads_sharded_invariant", "cond reads sharded invariant", condReads},
		{"carried_state_conflicts_with_sharded_weight", "carried loop state", carriedConflict},
		{"outer_sharded_body_unsharded_use", "used outside sharded block", bodyUnsharded},
		{"body_non_divisible_hidden", "not divisible", nonDivBody},
		{"speculative_while_loop", "speculative while_loop", specLoop},
	} {
		if _, ok := newSSAGraph(tc.req); !ok {
			t.Fatalf("%s: invalid test SSA graph", tc.name)
		}
		if _, err := ShardDefineFunctionTP(tc.req, 2); err == nil || !strings.Contains(err.Error(), tc.wantErr) {
			t.Errorf("%s: got err=%v, want substring %q", tc.name, err, tc.wantErr)
		}
	}
}

func makeMoEGraphInputs(req *pb.DefineFunctionRequest, numExperts int) []testTensor {
	inputs := make([]testTensor, int(req.GetNumInputs())+len(req.GetBoundInputHandles()))
	for i := range inputs {
		m := req.GetSlotMeta()[i]
		n, _ := shapeNumel(m.GetShape())
		switch m.GetDtype() {
		case "int32", "int64":
			data := make([]float64, n)
			for j := range data {
				data[j] = float64((j*3 + i) % numExperts)
			}
			inputs[i] = testTensor{shape: slices.Clone(m.GetShape()), data: data}
		case "int8", "uint8":
			data := make([]float64, n)
			for j := range data {
				data[j] = float64((j*37 + i*19 + 5) & 0xff)
			}
			inputs[i] = testTensor{shape: slices.Clone(m.GetShape()), data: data}
		default:
			inputs[i] = makeTestTensor(float64(i+1)*0.37, m.GetShape()...)
		}
	}
	return inputs
}

const testTPMoEBF16DSL = `%x: bf16[2, 6]
	%idx: i64[2, 3]
	%w_tok: bf16[6, 1]
	%res: bf16[2, 6]
	bound %w_gu: bf16[4, 16, 6]
	bound %w_dn: bf16[4, 6, 8]
	%gu_mv: bf16[2, 3, 16] = vxpu.bf16_indexed_matvec.default(%x, %w_gu, %idx)
	%gu: bf16[6, 16] = aten.reshape.default(%gu_mv, [6, 16])
	(%gate: bf16[6, 8], %up: bf16[6, 8]) = aten.chunk.default(%gu, 2, -1)
	%act: bf16[6, 8] = aten.silu.default(%gate)
	%mid: bf16[6, 8] = aten.mul.Tensor(%act, %up)
	%mid3: bf16[2, 3, 8] = aten.reshape.default(%mid, [2, 3, 8])
	%dn_mv: bf16[2, 3, 6] = vxpu.bf16_indexed_matvec.default(%mid3, %w_dn, %idx)
	%dn: bf16[6, 6] = aten.reshape.default(%dn_mv, [6, 6])
	%weighted: bf16[6, 6] = aten.mul.Tensor(%dn, %w_tok)
	%w3: bf16[2, 3, 6] = aten.view.default(%weighted, [2, 3, 6])
	%summed: bf16[2, 6] = aten.sum.dim_IntList(%w3, [1])
	%out: bf16[2, 6] = aten.add.Tensor(%summed, %res)
	return %out`

const testTPMoEFP4DSL = `%x: bf16[2, 64]
	%idx: i64[2, 3]
	%w_tok: f32[6, 1]
	bound %w_gu: i8[4, 256, 32]
	bound %s_gu: e8m0[4, 256, 2]
	bound %w_dn: i8[4, 64, 64]
	bound %s_dn: e8m0[4, 64, 4]
	%gu_mv: bf16[2, 3, 256] = vxpu.fp4_indexed_matvec.default(%x, %w_gu, %s_gu, %idx)
	%gu: bf16[6, 256] = aten.reshape.default(%gu_mv, [6, 256])
	(%gate: bf16[6, 128], %up: bf16[6, 128]) = aten.chunk.default(%gu, 2, -1)
	%gf0: f32[6, 128] = aten.to.dtype(%gate, f32)
	%gf: f32[6, 128] = aten.clamp.default(%gf0, max=2.0)
	%uf0: f32[6, 128] = aten.to.dtype(%up, f32)
	%uf: f32[6, 128] = aten.clamp.default(%uf0, -2.0, 2.0)
	%act: f32[6, 128] = aten.silu.default(%gf)
	%sw: f32[6, 128] = aten.mul.Tensor(%act, %uf)
	%sw_bf: bf16[6, 128] = aten.to.dtype(%sw, bf16)
	%sw_f32: f32[6, 128] = aten.to.dtype(%sw_bf, f32)
	%mw: f32[6, 128] = aten.mul.Tensor(%sw_f32, %w_tok)
	%mid: bf16[6, 128] = aten.to.dtype(%mw, bf16)
	%mid3: bf16[2, 3, 128] = aten.reshape.default(%mid, [2, 3, 128])
	%dn_mv: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%mid3, %w_dn, %s_dn, %idx)
	%out: bf16[2, 64] = aten.sum.dim_IntList(%dn_mv, [1])
	return %out`

func TestShardDefineFunctionTP_MoEBF16(t *testing.T) {
	t.Run("qwen3_style_decode_with_residual", func(t *testing.T) {
		req := parseATenGraph(t, testTPMoEBF16DSL)
		inputs := makeMoEGraphInputs(req, 4)
		for _, ws := range []int{2, 4} {
			p := assertTPPlanEquiv(t, req, ws, inputs)
			if p.ShardedBlocks != 1 {
				t.Fatalf("ws=%d ShardedBlocks=%d, want 1", ws, p.ShardedBlocks)
			}
			if !p.WeightShards[0].Sharded || p.WeightShards[0].Dim != 1 || !p.WeightShards[0].SplitHalves ||
				!p.WeightShards[1].Sharded || p.WeightShards[1].Dim != 2 || p.WeightShards[1].SplitHalves {
				t.Fatalf("ws=%d unexpected BF16 MoE weight shards: %+v", ws, p.WeightShards)
			}
			ops := opNamesOf(p.RankRequests[0])
			dnIdx := slices.Index(ops[1:], bf16IndexedMatvecWorkerOp) + 1
			arIdx := slices.Index(ops, TPAllReduceSumOp)
			addIdx := slices.Index(ops, "aten.add.Tensor")
			if dnIdx <= 0 || arIdx != dnIdx+1 || arIdx >= addIdx {
				t.Fatalf("ws=%d want %s immediately after down_proj before residual add; ops=%v", ws, TPAllReduceSumOp, ops)
			}
		}
	})

	t.Run("direct_3d_chunk_clamp_weight_before_down_and_topk1", func(t *testing.T) {
		direct3D := parseATenGraph(t, `%x: bf16[2, 6]
			%idx: i32[2, 2]
			%w_tok: bf16[2, 2, 1]
			bound %w_gu: bf16[4, 16, 6]
			bound %w_dn: bf16[4, 6, 8]
			%gu: bf16[2, 2, 16] = vxpu.bf16_indexed_matvec.default(%x, %w_gu, %idx)
			(%gate: bf16[2, 2, 8], %up: bf16[2, 2, 8]) = aten.chunk.default(%gu, 2, -1)
			%gf: f32[2, 2, 8] = aten._to_copy.default(%gate, dtype=f32)
			%gfc: f32[2, 2, 8] = aten.clamp_max.default(%gf, 1.5)
			%uf: f32[2, 2, 8] = aten._to_copy.default(%up, dtype=f32)
			%ufc: f32[2, 2, 8] = aten.clamp.default(%uf, -1.5, 1.5)
			%act: f32[2, 2, 8] = aten.silu.default(%gfc)
			%m0: f32[2, 2, 8] = aten.mul.Tensor(%act, %ufc)
			%m1: bf16[2, 2, 8] = aten._to_copy.default(%m0, dtype=bf16)
			%mw: bf16[2, 2, 8] = aten.mul.Tensor(%m1, %w_tok)
			%dn: bf16[2, 2, 6] = vxpu.bf16_indexed_matvec.default(%mw, %w_dn, %idx)
			return %dn`)
		for _, ws := range []int{2, 4} {
			p := assertTPPlanEquiv(t, direct3D, ws, makeMoEGraphInputs(direct3D, 4))
			if p.ShardedBlocks != 1 || !p.WeightShards[0].SplitHalves || p.WeightShards[1].Dim != 2 {
				t.Fatalf("ws=%d unexpected direct 3D plan: %+v", ws, p.WeightShards)
			}
		}

		topK1 := parseATenGraph(t, `%x: bf16[2, 6]
			%idx: i64[2, 1]
			bound %w_gu: bf16[4, 16, 6]
			bound %w_dn: bf16[4, 6, 8]
			%gu_mv: bf16[2, 1, 16] = vxpu.bf16_indexed_matvec.default(%x, %w_gu, %idx)
			%gu: bf16[2, 16] = aten.squeeze.dim(%gu_mv, 1)
			(%gate: bf16[2, 8], %up: bf16[2, 8]) = aten.chunk.default(%gu, 2, -1)
			%act: bf16[2, 8] = aten.silu.default(%gate)
			%mid: bf16[2, 8] = aten.mul.Tensor(%act, %up)
			%dn: bf16[2, 1, 6] = vxpu.bf16_indexed_matvec.default(%mid, %w_dn, %idx)
			return %dn`)
		p := assertTPPlanEquiv(t, topK1, 2, makeMoEGraphInputs(topK1, 4))
		if p.ShardedBlocks != 1 || !p.WeightShards[0].SplitHalves || p.WeightShards[1].Dim != 2 {
			t.Fatalf("topK=1 unexpected plan: %+v", p.WeightShards)
		}
	})

	t.Run("mixed_dense_mlp_and_moe", func(t *testing.T) {
		mixed := parseATenGraph(t, `%x: bf16[2, 6]
			%idx: i64[2, 2]
			bound %wg: bf16[8, 6]
			bound %wu: bf16[8, 6]
			bound %wd: bf16[6, 8]
			bound %w_gu: bf16[4, 16, 6]
			bound %w_dn: bf16[4, 6, 8]
			%wgt: bf16[6, 8] = aten.t.default(%wg)
			%dg: bf16[2, 8] = aten.mm.default(%x, %wgt)
			%wut: bf16[6, 8] = aten.t.default(%wu)
			%du: bf16[2, 8] = aten.mm.default(%x, %wut)
			%da: bf16[2, 8] = aten.silu.default(%dg)
			%dm: bf16[2, 8] = aten.mul.Tensor(%da, %du)
			%wdt: bf16[8, 6] = aten.t.default(%wd)
			%shared: bf16[2, 6] = aten.mm.default(%dm, %wdt)
			%gu_mv: bf16[2, 2, 16] = vxpu.bf16_indexed_matvec.default(%x, %w_gu, %idx)
			%gu: bf16[4, 16] = aten.reshape.default(%gu_mv, [4, 16])
			(%eg: bf16[4, 8], %eu: bf16[4, 8]) = aten.chunk.default(%gu, 2, -1)
			%ea: bf16[4, 8] = aten.silu.default(%eg)
			%em: bf16[4, 8] = aten.mul.Tensor(%ea, %eu)
			%em3: bf16[2, 2, 8] = aten.reshape.default(%em, [2, 2, 8])
			%dn_mv: bf16[2, 2, 6] = vxpu.bf16_indexed_matvec.default(%em3, %w_dn, %idx)
			%routed: bf16[2, 6] = aten.sum.dim_IntList(%dn_mv, [1])
			%out: bf16[2, 6] = aten.add.Tensor(%shared, %routed)
			return %out`)
		p := assertTPPlanEquiv(t, mixed, 2, makeMoEGraphInputs(mixed, 4))
		if p.ShardedBlocks != 2 || p.WeightShards[0].SplitHalves || !p.WeightShards[3].SplitHalves || p.WeightShards[4].Dim != 2 {
			t.Fatalf("mixed dense+MoE plan unexpected: blocks=%d shards=%+v", p.ShardedBlocks, p.WeightShards)
		}
	})
}

func TestShardDefineFunctionTP_MoEFP4(t *testing.T) {
	req := parseATenGraph(t, testTPMoEFP4DSL)
	inputs := makeMoEGraphInputs(req, 4)
	for _, ws := range []int{2, 4} {
		p := assertTPPlanEquiv(t, req, ws, inputs)
		if p.ShardedBlocks != 1 {
			t.Fatalf("ws=%d ShardedBlocks=%d, want 1", ws, p.ShardedBlocks)
		}
		wantSpecs := []struct {
			dim   int
			split bool
			shape []int64
		}{
			{1, true, []int64{4, int64(256 / ws), 32}},
			{1, true, []int64{4, int64(256 / ws), 2}},
			{2, false, []int64{4, 64, int64(64 / ws)}},
			{2, false, []int64{4, 64, int64(4 / ws)}},
		}
		for i, want := range wantSpecs {
			got := p.WeightShards[i]
			if !got.Sharded || got.Dim != want.dim || got.SplitHalves != want.split || !slices.Equal(got.RankShapes[0], want.shape) {
				t.Fatalf("ws=%d weight[%d] = %+v, want dim=%d split=%v shape=%v", ws, i, got, want.dim, want.split, want.shape)
			}
		}
		ops := opNamesOf(p.RankRequests[0])
		dnIdx := slices.Index(ops[1:], fp4IndexedMatvecWorkerOp) + 1
		arIdx := slices.Index(ops, TPAllReduceSumOp)
		if dnIdx <= 0 || arIdx != dnIdx+1 {
			t.Fatalf("ws=%d want %s immediately after fp4 down_proj; ops=%v", ws, TPAllReduceSumOp, ops)
		}
	}
}

func TestShardDefineFunctionTP_MoESplitTensor(t *testing.T) {
	splitSizeOf := func(t *testing.T, op *pb.FunctionOp) int64 {
		t.Helper()
		b, ok := bindOp(op, "aten.split.Tensor", 2, "self", "split_size", "dim")
		if !ok {
			t.Fatalf("bind aten.split.Tensor failed: %+v", op)
		}
		v, ok := argInt(b[1])
		if !ok {
			t.Fatalf("missing split_size int in %+v", op)
		}
		return v
	}

	t.Run("fp4_indexed_matvec_deepseek_style", func(t *testing.T) {
		dsl := strings.Replace(testTPMoEFP4DSL, "aten.chunk.default(%gu, 2, -1)", "aten.split.Tensor(%gu, 128, -1)", 1)
		req := parseATenGraph(t, dsl)
		inputs := makeMoEGraphInputs(req, 4)
		for _, ws := range []int{2, 4} {
			p := assertTPPlanEquiv(t, req, ws, inputs)
			if p.ShardedBlocks != 1 {
				t.Fatalf("ws=%d ShardedBlocks=%d, want 1", ws, p.ShardedBlocks)
			}
			wantSpecs := []struct {
				dim   int
				split bool
				shape []int64
			}{
				{1, true, []int64{4, int64(256 / ws), 32}},
				{1, true, []int64{4, int64(256 / ws), 2}},
				{2, false, []int64{4, 64, int64(64 / ws)}},
				{2, false, []int64{4, 64, int64(4 / ws)}},
			}
			for i, want := range wantSpecs {
				got := p.WeightShards[i]
				if !got.Sharded || got.Dim != want.dim || got.SplitHalves != want.split || !slices.Equal(got.RankShapes[0], want.shape) {
					t.Fatalf("ws=%d weight[%d] = %+v, want dim=%d split=%v shape=%v", ws, i, got, want.dim, want.split, want.shape)
				}
			}
			ops := opNamesOf(p.RankRequests[0])
			splitIdx := slices.Index(ops, "aten.split.Tensor")
			dnIdx := slices.Index(ops[1:], fp4IndexedMatvecWorkerOp) + 1
			arIdx := slices.Index(ops, TPAllReduceSumOp)
			if splitIdx < 0 || dnIdx <= splitIdx || arIdx != dnIdx+1 {
				t.Fatalf("ws=%d unexpected op order %v", ws, ops)
			}
			if got := splitSizeOf(t, p.RankRequests[0].GetOps()[splitIdx]); got != int64(128/ws) {
				t.Fatalf("ws=%d sharded split_size = %d, want %d", ws, got, 128/ws)
			}
		}
	})

	t.Run("kwargs_and_unsharded_non_sharded_dim_split_unchanged", func(t *testing.T) {
		dsl := strings.Replace(testTPMoEFP4DSL, "aten.chunk.default(%gu, 2, -1)", "aten.split.Tensor(%gu, split_size=128, dim=-1)", 1)
		dsl = strings.Replace(dsl, "return %out", `(%x0: bf16[1, 64], %x1: bf16[1, 64]) = aten.split.Tensor(%x, 1, 0)
	%xcat: bf16[2, 64] = aten.cat.default([%x0, %x1], 0)
	%res: bf16[2, 64] = aten.add.Tensor(%out, %xcat)
	return %res`, 1)
		req := parseATenGraph(t, dsl)
		p := assertTPPlanEquiv(t, req, 4, makeMoEGraphInputs(req, 4))
		var gotSizes []int64
		for _, op := range p.RankRequests[0].GetOps() {
			if op.GetOp() == "aten.split.Tensor" {
				gotSizes = append(gotSizes, splitSizeOf(t, op))
			}
		}
		if !slices.Equal(gotSizes, []int64{32, 1}) {
			t.Fatalf("split_sizes = %v, want [32 1]", gotSizes)
		}
	})

	t.Run("fail_closed", func(t *testing.T) {
		bf16Split := func(guN, dnK int, body, ret string) *pb.DefineFunctionRequest {
			return parseATenGraph(t, fmt.Sprintf(`%%x: bf16[2, 6]
				%%idx: i64[2, 2]
				bound %%w_gu: bf16[4, %d, 6]
				bound %%w_dn: bf16[4, 6, %d]
				%%gu_mv: bf16[2, 2, %d] = vxpu.bf16_indexed_matvec.default(%%x, %%w_gu, %%idx)
				%%gu: bf16[4, %d] = aten.reshape.default(%%gu_mv, [4, %d])
				%s
				%%mid3: bf16[2, 2, %d] = aten.reshape.default(%%mid, [2, 2, %d])
				%%out: bf16[2, 2, 6] = vxpu.bf16_indexed_matvec.default(%%mid3, %%w_dn, %%idx)
				return %s`, guN, dnK, guN, guN, guN, body, dnK, dnK, ret))
		}
		cases := []struct {
			name, wantErr string
			ws            int
			req           *pb.DefineFunctionRequest
		}{
			{"non_equal_split", "no shardable", 2, bf16Split(16, 12, `
				(%gate: bf16[4, 12], %up: bf16[4, 4]) = aten.split.Tensor(%gu, 12, -1)
				%mid: bf16[4, 12] = aten.silu.default(%gate)`, "%out")},
			{"split_along_non_sharded_dim", "no shardable", 2, bf16Split(8, 8, `
				(%a: bf16[2, 8], %b: bf16[2, 8]) = aten.split.Tensor(%gu, 2, 0)
				%act: bf16[2, 8] = aten.silu.default(%a)
				%mul: bf16[2, 8] = aten.mul.Tensor(%act, %b)
				%mid: bf16[4, 8] = aten.cat.default([%mul, %b], 0)`, "%out")},
			{"unsupported_unpack_outputs_3", "no shardable", 2, bf16Split(24, 8, `
				(%a: bf16[4, 8], %b: bf16[4, 8], %c: bf16[4, 8]) = aten.split.Tensor(%gu, 8, -1)
				%act: bf16[4, 8] = aten.silu.default(%a)
				%mid: bf16[4, 8] = aten.mul.Tensor(%act, %b)`, "%out")},
			{"unsupported_unpack_outputs_0", "no shardable", 2, bf16Split(16, 8, `
				%mid: bf16[4, 8] = aten.split.Tensor(%gu, 8, -1)`, "%out")},
			{"split_size_not_divisible_by_world_size", "not divisible", 4, bf16Split(12, 6, `
				(%gate: bf16[4, 6], %up: bf16[4, 6]) = aten.split.Tensor(%gu, 6, -1)
				%act: bf16[4, 6] = aten.silu.default(%gate)
				%mid: bf16[4, 6] = aten.mul.Tensor(%act, %up)`, "%out")},
			{"escaping_split_output", "no shardable", 2, bf16Split(16, 8, `
				(%gate: bf16[4, 8], %up: bf16[4, 8]) = aten.split.Tensor(%gu, 8, -1)
				%act: bf16[4, 8] = aten.silu.default(%gate)
				%mid: bf16[4, 8] = aten.mul.Tensor(%act, %up)`, "%out, %gate")},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if _, ok := newSSAGraph(tc.req); !ok {
					t.Fatalf("invalid test SSA graph")
				}
				if _, err := ShardDefineFunctionTP(tc.req, tc.ws); err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("got err=%v, want substring %q", err, tc.wantErr)
				}
			})
		}
	})

	t.Run("while_loop_unsharded_outer_moe_preserves_other_blocks", func(t *testing.T) {
		bodyBlock := parseATenGraph(t, `%x: bf16[2, 64]
			%idx: i64[2, 3]
			%w_tok: f32[6, 1]
			bound %w_sg: bf16[16, 64]
			bound %w_su: bf16[16, 64]
			bound %w_sd: bf16[64, 16]
			bound %w_gu: i8[4, 256, 32]
			bound %s_gu: e8m0[4, 256, 2]
			bound %w_dn: i8[4, 64, 64]
			bound %s_dn: e8m0[4, 64, 4]
			%w_sgt: bf16[64, 16] = aten.t.default(%w_sg)
			%sg: bf16[2, 16] = aten.mm.default(%x, %w_sgt)
			%w_sut: bf16[64, 16] = aten.t.default(%w_su)
			%su: bf16[2, 16] = aten.mm.default(%x, %w_sut)
			%sact: bf16[2, 16] = aten.silu.default(%sg)
			%smid: bf16[2, 16] = aten.mul.Tensor(%sact, %su)
			%w_sdt: bf16[16, 64] = aten.t.default(%w_sd)
			%shared: bf16[2, 64] = aten.mm.default(%smid, %w_sdt)
			%gu_mv: bf16[2, 3, 256] = vxpu.fp4_indexed_matvec.default(%x, %w_gu, %s_gu, %idx)
			%gu: bf16[6, 256] = aten.reshape.default(%gu_mv, [6, 256])
			(%gate: bf16[6, 128], %up: bf16[6, 128]) = aten.split.Tensor(%gu, 128, -1)
			%gf0: f32[6, 128] = aten.to.dtype(%gate, f32)
			%gf: f32[6, 128] = aten.clamp.default(%gf0, max=2.0)
			%uf0: f32[6, 128] = aten.to.dtype(%up, f32)
			%uf: f32[6, 128] = aten.clamp.default(%uf0, -2.0, 2.0)
			%act: f32[6, 128] = aten.silu.default(%gf)
			%midf: f32[6, 128] = aten.mul.Tensor(%act, %uf)
			%midb: bf16[6, 128] = aten.to.dtype(%midf, bf16)
			%midw0: f32[6, 128] = aten.to.dtype(%midb, f32)
			%midw1: f32[6, 128] = aten.mul.Tensor(%midw0, %w_tok)
			%midw: bf16[6, 128] = aten.to.dtype(%midw1, bf16)
			%mid3: bf16[2, 3, 128] = aten.reshape.default(%midw, [2, 3, 128])
			%dn: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%mid3, %w_dn, %s_dn, %idx)
			%routed: bf16[2, 64] = aten.sum.dim_IntList(%dn, [1])
			%out: bf16[2, 64] = aten.add.Tensor(%shared, %routed)
			return %out`)
		req := wrapTPWhileLoop(bodyBlock, 2, false)
		// Add an unsharded outer prefill op reading w_gu (slot 7) and s_gu (slot 8).
		req.Ops = append(req.Ops, &pb.FunctionOp{
			Op:   fp4IndexedMatvecWorkerOp,
			Args: []*pb.OpArg{opSlotArg(1), opSlotArg(7), opSlotArg(8), opSlotArg(2)},
		})
		req.SlotMeta = append(req.SlotMeta, &pb.SlotMeta{Dtype: "bfloat16", Shape: []int64{2, 3, 256}})
		inputs := makeMoEGraphInputs(req, 4)
		inputs[0] = testTensor{data: []float64{0}}
		p := assertTPPlanEquiv(t, req, 4, inputs)
		if p.ShardedBlocks != 1 {
			t.Fatalf("ShardedBlocks = %d, want 1 (shared MLP sharded, conflicting MoE skipped)", p.ShardedBlocks)
		}
		for i := range 3 {
			if !p.WeightShards[i].Sharded {
				t.Fatalf("shared MLP weight[%d] should be sharded: %+v", i, p.WeightShards[i])
			}
		}
		for i := 3; i < 7; i++ {
			if p.WeightShards[i].Sharded {
				t.Fatalf("conflicting MoE weight[%d] should stay replicated: %+v", i, p.WeightShards[i])
			}
		}
		bodyOps := p.RankRequests[0].GetOps()[0].GetWhileLoop().GetBody().GetOps()
		arCount := 0
		for _, op := range bodyOps {
			if op.GetOp() == TPAllReduceSumOp {
				arCount++
			}
			if op.GetOp() == "aten.split.Tensor" && splitSizeOf(t, op) != 128 {
				t.Fatalf("unsharded MoE aten.split.Tensor split_size = %d, want 128", splitSizeOf(t, op))
			}
		}
		if arCount != 1 {
			t.Fatalf("body all-reduce count = %d, want 1", arCount)
		}
	})

	t.Run("while_loop_conflicting_shard_dim_preserves_other_blocks", func(t *testing.T) {
		twoMLP := parseATenGraph(t, `%x: f32[4, 8]
			bound %wa1: f32[8, 8]
			bound %wa2: f32[8, 8]
			bound %wb1: f32[8, 8]
			bound %wb2: f32[8, 8]
			%wa1t: f32[8, 8] = aten.t.default(%wa1)
			%ha: f32[4, 8] = aten.mm.default(%x, %wa1t)
			%aa: f32[4, 8] = aten.silu.default(%ha)
			%wa2t: f32[8, 8] = aten.t.default(%wa2)
			%oa: f32[4, 8] = aten.mm.default(%aa, %wa2t)
			%wb1t: f32[8, 8] = aten.t.default(%wb1)
			%hb: f32[4, 8] = aten.mm.default(%x, %wb1t)
			%ab: f32[4, 8] = aten.silu.default(%hb)
			%wb2t: f32[8, 8] = aten.t.default(%wb2)
			%ob: f32[4, 8] = aten.mm.default(%ab, %wb2t)
			%out: f32[4, 8] = aten.add.Tensor(%oa, %ob)
			return %out`)
		req := wrapTPWhileLoop(twoMLP, 2, true)
		wl := req.Ops[len(req.Ops)-1].WhileLoop
		wl.InvariantSlots[2], wl.InvariantSlots[3] = wl.InvariantSlots[3], wl.InvariantSlots[2]
		p := assertTPPlanEquiv(t, req, 2, makeWhileLoopInputs(req))
		if p.ShardedBlocks != 2 || !p.WeightShards[0].Sharded || !p.WeightShards[1].Sharded ||
			p.WeightShards[2].Sharded || p.WeightShards[3].Sharded {
			t.Fatalf("unexpected plan for partial while_loop dim conflict: blocks=%d shards=%+v", p.ShardedBlocks, p.WeightShards)
		}
	})
}

func TestShardDefineFunctionTP_WhileLoopMoE(t *testing.T) {
	hasAR := func(ops []*pb.FunctionOp) bool {
		return slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool { return op.GetOp() == TPAllReduceSumOp })
	}

	bf16Block := parseATenGraph(t, `%x: bf16[2, 6]
		%idx: i64[2, 2]
		bound %w_gu: bf16[4, 16, 6]
		bound %w_dn: bf16[4, 6, 8]
		%gu_mv: bf16[2, 2, 16] = vxpu.bf16_indexed_matvec.default(%x, %w_gu, %idx)
		%gu: bf16[4, 16] = aten.reshape.default(%gu_mv, [4, 16])
		(%gate: bf16[4, 8], %up: bf16[4, 8]) = aten.chunk.default(%gu, 2, -1)
		%act: bf16[4, 8] = aten.silu.default(%gate)
		%mid: bf16[4, 8] = aten.mul.Tensor(%act, %up)
		%mid3: bf16[2, 2, 8] = aten.reshape.default(%mid, [2, 2, 8])
		%dn_mv: bf16[2, 2, 6] = vxpu.bf16_indexed_matvec.default(%mid3, %w_dn, %idx)
		%out: bf16[2, 6] = aten.sum.dim_IntList(%dn_mv, [1])
		return %out`)
	loopBF16 := wrapTPWhileLoop(bf16Block, 3, false)
	bf16In := makeMoEGraphInputs(loopBF16, 4)
	bf16In[0] = testTensor{data: []float64{0}}
	for _, ws := range []int{2, 4} {
		p := assertTPPlanEquiv(t, loopBF16, ws, bf16In)
		wl := p.RankRequests[0].GetOps()[0].GetWhileLoop()
		if p.ShardedBlocks != 1 || !hasAR(wl.GetBody().GetOps()) ||
			!slices.Equal(wl.GetCond().GetSlotMeta()[3].GetShape(), []int64{4, int64(16 / ws), 6}) ||
			!slices.Equal(wl.GetBody().GetSlotMeta()[4].GetShape(), []int64{4, 6, int64(8 / ws)}) ||
			!p.WeightShards[0].SplitHalves || p.WeightShards[1].Dim != 2 {
			t.Fatalf("ws=%d unexpected BF16 MoE while_loop plan: blocks=%d shards=%+v", ws, p.ShardedBlocks, p.WeightShards)
		}
	}

	prefillAndLoop := wrapTPWhileLoop(bf16Block, 2, true)
	preIn := makeMoEGraphInputs(prefillAndLoop, 4)
	preIn[0] = testTensor{data: []float64{0}}
	pBoth := assertTPPlanEquiv(t, prefillAndLoop, 2, preIn)
	ops := pBoth.RankRequests[0].GetOps()
	if pBoth.ShardedBlocks != 2 || !hasAR(ops) || !hasAR(ops[len(ops)-1].GetWhileLoop().GetBody().GetOps()) {
		t.Fatalf("prefill+loop BF16 MoE unexpected plan: blocks=%d", pBoth.ShardedBlocks)
	}

	fp4Block := parseATenGraph(t, testTPMoEFP4DSL)
	loopFP4 := wrapTPWhileLoop(fp4Block, 2, false)
	fp4In := makeMoEGraphInputs(loopFP4, 4)
	fp4In[0] = testTensor{data: []float64{0}}
	for _, ws := range []int{2, 4} {
		p := assertTPPlanEquiv(t, loopFP4, ws, fp4In)
		wl := p.RankRequests[0].GetOps()[0].GetWhileLoop()
		if p.ShardedBlocks != 1 || !hasAR(wl.GetBody().GetOps()) ||
			!p.WeightShards[0].SplitHalves || !p.WeightShards[1].SplitHalves ||
			p.WeightShards[2].Dim != 2 || p.WeightShards[3].Dim != 2 {
			t.Fatalf("ws=%d unexpected FP4 MoE while_loop plan: blocks=%d shards=%+v", ws, p.ShardedBlocks, p.WeightShards)
		}
	}
}

func TestShardDefineFunctionTP_MoEFailClosed(t *testing.T) {
	bf16MoE := func(inter int, extra, mid, inDown, ret string) *pb.DefineFunctionRequest {
		return parseATenGraph(t, fmt.Sprintf(`%%x: bf16[2, 6]
			%%idx: i64[2, 2]
			bound %%w_gu: bf16[4, %d, 6]
			%s
			bound %%w_dn: bf16[4, 6, %d]
			%%gu_mv: bf16[2, 2, %d] = vxpu.bf16_indexed_matvec.default(%%x, %%w_gu, %%idx)
			%%gu: bf16[4, %d] = aten.reshape.default(%%gu_mv, [4, %d])
			(%%gate: bf16[4, %d], %%up: bf16[4, %d]) = aten.chunk.default(%%gu, 2, -1)
			%%act: bf16[4, %d] = aten.silu.default(%%gate)
			%%mul: bf16[4, %d] = aten.mul.Tensor(%%act, %%up)
			%s
			%%mid3: bf16[2, 2, %d] = aten.reshape.default(%s, [2, 2, %d])
			%%out: bf16[2, 2, 6] = vxpu.bf16_indexed_matvec.default(%%mid3, %%w_dn, %%idx)
			return %s`,
			2*inter, extra, inter, 2*inter, 2*inter, 2*inter, inter, inter, inter, inter, mid, inter, inDown, inter, ret))
	}
	fp4MoE := func(inter, numBlocks int) *pb.DefineFunctionRequest {
		return parseATenGraph(t, fmt.Sprintf(`%%x: bf16[2, 64]
			%%idx: i64[2, 2]
			bound %%w_gu: i8[4, %d, 32]
			bound %%s_gu: e8m0[4, %d, 2]
			bound %%w_dn: i8[4, 64, %d]
			bound %%s_dn: e8m0[4, 64, %d]
			%%gu_mv: bf16[2, 2, %d] = vxpu.fp4_indexed_matvec.default(%%x, %%w_gu, %%s_gu, %%idx)
			%%gu: bf16[4, %d] = aten.reshape.default(%%gu_mv, [4, %d])
			(%%gate: bf16[4, %d], %%up: bf16[4, %d]) = aten.chunk.default(%%gu, 2, -1)
			%%act: bf16[4, %d] = aten.silu.default(%%gate)
			%%mid: bf16[4, %d] = aten.mul.Tensor(%%act, %%up)
			%%mid3: bf16[2, 2, %d] = aten.reshape.default(%%mid, [2, 2, %d])
			%%out: bf16[2, 2, 64] = vxpu.fp4_indexed_matvec.default(%%mid3, %%w_dn, %%s_dn, %%idx)
			return %%out`,
			2*inter, 2*inter, inter/2, numBlocks, 2*inter, 2*inter, 2*inter, inter, inter, inter, inter, inter, inter))
	}

	for _, tc := range []struct {
		name    string
		ws      int
		wantErr string
		req     *pb.DefineFunctionRequest
	}{
		{"bf16_non_divisible_inter_ws2", 2, "not divisible", bf16MoE(7, "", "", "%mul", "%out")},
		{"bf16_double_divisible_but_half_not_ws4", 4, "not divisible", bf16MoE(6, "", "", "%mul", "%out")},
		{"fp4_packed_bytes_not_divisible", 2, "fp4 packed dim", fp4MoE(6, 2)},
		{"fp4_scale_blocks_not_divisible", 4, "fp4 scale blocks", fp4MoE(64, 2)},
		{"escaping_chunk_output", 2, "no shardable", bf16MoE(8, "", "", "%mul", "%out, %gate")},
		{"unsafe_rmsnorm_between_projections", 2, "no shardable", bf16MoE(8, "bound %nw: bf16[8]", "%n: bf16[4, 8] = aten.rms_norm.default(%mul, [8], weight=%nw, eps=1e-6)", "%n", "%out")},
		{"noop_squeeze_on_sharded_dim", 2, "no shardable", bf16MoE(2, "", "%sq: bf16[4, 2] = aten.squeeze.dim(%mul, 1)", "%sq", "%out")},
	} {
		if _, ok := newSSAGraph(tc.req); !ok {
			t.Fatalf("%s: invalid test SSA graph", tc.name)
		}
		if _, err := ShardDefineFunctionTP(tc.req, tc.ws); err == nil || !strings.Contains(err.Error(), tc.wantErr) {
			t.Errorf("%s: got err=%v, want substring %q", tc.name, err, tc.wantErr)
		}
	}
}

func makeGroupedMMInputs(req *pb.DefineFunctionRequest, offs []float64, indexMod int64) []testTensor {
	inputs := make([]testTensor, int(req.GetNumInputs())+len(req.GetBoundInputHandles()))
	for i := range inputs {
		m := req.GetSlotMeta()[i]
		n, _ := shapeNumel(m.GetShape())
		switch m.GetDtype() {
		case "int32":
			inputs[i] = testTensor{shape: slices.Clone(m.GetShape()), data: slices.Clone(offs)}
		case "int64":
			data := make([]float64, n)
			for j := range data {
				data[j] = float64(int64(j*3+1) % indexMod)
			}
			inputs[i] = testTensor{shape: slices.Clone(m.GetShape()), data: data}
		case "int8", "uint8":
			data := make([]float64, n)
			for j := range data {
				data[j] = float64((j*37 + i*19 + 5) & 0xff)
			}
			inputs[i] = testTensor{shape: slices.Clone(m.GetShape()), data: data}
		default:
			inputs[i] = makeTestTensor(float64(i+1)*0.37, m.GetShape()...)
		}
	}
	return inputs
}

const testTPMoEFP4GroupedDSL = `%x: bf16[6, 64]
	%tok_idx: i64[12]
	%inv_perm: i64[12]
	%offs: i32[4]
	%w_sorted: f32[12, 1]
	bound %w_gu: i8[4, 256, 32]
	bound %s_gu: e8m0[4, 256, 2]
	bound %w_dn: i8[4, 64, 64]
	bound %s_dn: e8m0[4, 64, 4]
	%x_g: bf16[12, 64] = aten.index_select.default(%x, 0, %tok_idx)
	%gu: bf16[12, 256] = vxpu.fp4_grouped_mm.default(%x_g, %w_gu, %s_gu, %offs)
	(%gate: bf16[12, 128], %up: bf16[12, 128]) = aten.chunk.default(%gu, 2, -1)
	%gf0: f32[12, 128] = aten.to.dtype(%gate, f32)
	%gf: f32[12, 128] = aten.clamp.default(%gf0, max=2.0)
	%uf0: f32[12, 128] = aten.to.dtype(%up, f32)
	%uf: f32[12, 128] = aten.clamp.default(%uf0, -2.0, 2.0)
	%act: f32[12, 128] = aten.silu.default(%gf)
	%sw: f32[12, 128] = aten.mul.Tensor(%act, %uf)
	%sw_bf: bf16[12, 128] = aten.to.dtype(%sw, bf16)
	%sw_f32: f32[12, 128] = aten.to.dtype(%sw_bf, f32)
	%mw: f32[12, 128] = aten.mul.Tensor(%sw_f32, %w_sorted)
	%mid0: bf16[12, 128] = aten.to.dtype(%mw, bf16)
	%mid: bf16[12, 128] = aten.contiguous.default(%mid0)
	%out_g: bf16[12, 64] = vxpu.fp4_grouped_mm.default(%mid, %w_dn, %s_dn, %offs)
	%out_u: bf16[12, 64] = aten.index_select.default(%out_g, 0, %inv_perm)
	%out3: bf16[6, 2, 64] = aten.view.default(%out_u, [6, 2, 64])
	%out: bf16[6, 64] = aten.sum.dim_IntList(%out3, [1])
	return %out`

const testTPMoEFP8GroupedDSL = `%x: bf16[6, 12]
	%offs: i32[4]
	%w_sorted: bf16[6, 1]
	bound %w_gu: fp8[4, 32, 12]
	bound %s_gu: f32[4, 8, 3]
	bound %w_dn: fp8[4, 12, 16]
	bound %s_dn: f32[4, 3, 4]
	%gu: bf16[6, 32] = vxpu.fp8_block_grouped_mm.default(%x, %w_gu, %s_gu, %offs, 4, 4, true)
	(%gate: bf16[6, 16], %up: bf16[6, 16]) = aten.chunk.default(%gu, 2, -1)
	%act: bf16[6, 16] = aten.silu.default(%gate)
	%sw: bf16[6, 16] = aten.mul.Tensor(%act, %up)
	%mw: bf16[6, 16] = aten.mul.Tensor(%sw, %w_sorted)
	%mid: bf16[6, 16] = aten.contiguous.default(%mw)
	%out: bf16[6, 12] = vxpu.fp8_block_grouped_mm.default(%mid, %w_dn, %s_dn, %offs, 4, 4, true)
	return %out`

func TestShardDefineFunctionTP_MoEFP4GroupedMM(t *testing.T) {
	t.Run("deepseek_prefill_with_clamp_weight_before_down_and_index_select", func(t *testing.T) {
		req := parseATenGraph(t, testTPMoEFP4GroupedDSL)
		inputs := makeGroupedMMInputs(req, []float64{3, 3, 8, 12}, 6)
		// inv_perm is a permutation of [0..11].
		for i := range inputs[2].data {
			inputs[2].data[i] = float64((i*5 + 1) % 12)
		}
		for _, ws := range []int{2, 4} {
			p := assertTPPlanEquiv(t, req, ws, inputs)
			if p.ShardedBlocks != 1 {
				t.Fatalf("ws=%d ShardedBlocks=%d, want 1", ws, p.ShardedBlocks)
			}
			wantSpecs := []struct {
				dim   int
				split bool
				shape []int64
			}{
				{1, true, []int64{4, int64(256 / ws), 32}},
				{1, true, []int64{4, int64(256 / ws), 2}},
				{2, false, []int64{4, 64, int64(64 / ws)}},
				{2, false, []int64{4, 64, int64(4 / ws)}},
			}
			for i, want := range wantSpecs {
				got := p.WeightShards[i]
				if !got.Sharded || got.Dim != want.dim || got.SplitHalves != want.split || !slices.Equal(got.RankShapes[0], want.shape) {
					t.Fatalf("ws=%d weight[%d] = %+v, want dim=%d split=%v shape=%v", ws, i, got, want.dim, want.split, want.shape)
				}
			}
			// offs (slot 3) remains replicated [4].
			if gotOffs := p.RankRequests[0].GetSlotMeta()[3].GetShape(); !slices.Equal(gotOffs, []int64{4}) {
				t.Fatalf("ws=%d offs shape = %v, want [4]", ws, gotOffs)
			}
			ops := opNamesOf(p.RankRequests[0])
			firstGMM := slices.Index(ops, fp4GroupedMMWorkerOp)
			dnIdx := firstGMM + 1 + slices.Index(ops[firstGMM+1:], fp4GroupedMMWorkerOp)
			arIdx := slices.Index(ops, TPAllReduceSumOp)
			if firstGMM < 0 || dnIdx <= firstGMM || arIdx != dnIdx+1 {
				t.Fatalf("ws=%d want %s immediately after fp4 down_proj; ops=%v", ws, TPAllReduceSumOp, ops)
			}
		}
	})

	t.Run("fp16_and_mixed_dense_mlp", func(t *testing.T) {
		req := parseATenGraph(t, `%x: f16[8, 64]
			%offs: i32[4]
			bound %wg: f16[16, 64]
			bound %wu: f16[16, 64]
			bound %wd: f16[64, 16]
			bound %w_gu: u8[4, 256, 32]
			bound %s_gu: f32[4, 256, 2]
			bound %w_dn: u8[4, 64, 64]
			bound %s_dn: f32[4, 64, 4]
			%wgt: f16[64, 16] = aten.t.default(%wg)
			%dg: f16[8, 16] = aten.mm.default(%x, %wgt)
			%wut: f16[64, 16] = aten.t.default(%wu)
			%du: f16[8, 16] = aten.mm.default(%x, %wut)
			%da: f16[8, 16] = aten.silu.default(%dg)
			%dm: f16[8, 16] = aten.mul.Tensor(%da, %du)
			%wdt: f16[16, 64] = aten.t.default(%wd)
			%shared: f16[8, 64] = aten.mm.default(%dm, %wdt)
			%gu: f16[8, 256] = vxpu.fp4_grouped_mm.default(%x, %w_gu, %s_gu, %offs)
			(%eg: f16[8, 128], %eu: f16[8, 128]) = aten.chunk.default(%gu, 2, -1)
			%ea: f16[8, 128] = aten.silu.default(%eg)
			%em: f16[8, 128] = aten.mul.Tensor(%ea, %eu)
			%emc: f16[8, 128] = aten.contiguous.default(%em)
			%routed: f16[8, 64] = vxpu.fp4_grouped_mm.default(%emc, %w_dn, %s_dn, %offs)
			%out: f16[8, 64] = aten.add.Tensor(%shared, %routed)
			return %out`)
		p := assertTPPlanEquiv(t, req, 2, makeGroupedMMInputs(req, []float64{2, 5, 5, 8}, 8))
		if p.ShardedBlocks != 2 || p.WeightShards[0].SplitHalves || !p.WeightShards[3].SplitHalves ||
			!p.WeightShards[4].SplitHalves || p.WeightShards[5].Dim != 2 || p.WeightShards[6].Dim != 2 {
			t.Fatalf("mixed dense+fp4 grouped_mm plan unexpected: blocks=%d shards=%+v", p.ShardedBlocks, p.WeightShards)
		}
	})
}

func TestShardDefineFunctionTP_MoEFP8BlockGroupedMM(t *testing.T) {
	t.Run("paired_halves_and_block_scale_sharding", func(t *testing.T) {
		req := parseATenGraph(t, testTPMoEFP8GroupedDSL)
		inputs := makeGroupedMMInputs(req, []float64{0, 2, 4, 6}, 6)
		for _, ws := range []int{2, 4} {
			p := assertTPPlanEquiv(t, req, ws, inputs)
			if p.ShardedBlocks != 1 {
				t.Fatalf("ws=%d ShardedBlocks=%d, want 1", ws, p.ShardedBlocks)
			}
			wantSpecs := []struct {
				dim   int
				split bool
				shape []int64
			}{
				{1, true, []int64{4, int64(32 / ws), 12}},
				{1, true, []int64{4, int64(8 / ws), 3}},
				{2, false, []int64{4, 12, int64(16 / ws)}},
				{2, false, []int64{4, 3, int64(4 / ws)}},
			}
			for i, want := range wantSpecs {
				got := p.WeightShards[i]
				if !got.Sharded || got.Dim != want.dim || got.SplitHalves != want.split || !slices.Equal(got.RankShapes[0], want.shape) {
					t.Fatalf("ws=%d weight[%d] = %+v, want dim=%d split=%v shape=%v", ws, i, got, want.dim, want.split, want.shape)
				}
			}
			if gotOffs := p.RankRequests[0].GetSlotMeta()[1].GetShape(); !slices.Equal(gotOffs, []int64{4}) {
				t.Fatalf("ws=%d offs shape = %v, want [4]", ws, gotOffs)
			}
			ops := opNamesOf(p.RankRequests[0])
			dnIdx := slices.Index(ops[1:], fp8BlockGroupedMMWorkerOp) + 1
			arIdx := slices.Index(ops, TPAllReduceSumOp)
			if dnIdx <= 0 || arIdx != dnIdx+1 {
				t.Fatalf("ws=%d want %s immediately after fp8 down_proj; ops=%v", ws, TPAllReduceSumOp, ops)
			}
		}
	})

	t.Run("non_divisible_hidden_dim_with_block_size_128_and_kwarg_default_transpose", func(t *testing.T) {
		// Hidden dim H=192 is not divisible by block_k=128 (sK=2), which is valid because
		// only the intermediate dim I=512 (sI=4) is partitioned across TP ranks.
		req := parseATenGraph(t, `%x: bf16[4, 192]
			%offs: i32[2]
			bound %w_gu: fp8[2, 1024, 192]
			bound %s_gu: f32[2, 8, 2]
			bound %w_dn: fp8[2, 192, 512]
			bound %s_dn: f32[2, 2, 4]
			%gu: bf16[4, 1024] = vxpu.fp8_block_grouped_mm.default(%x, %w_gu, %s_gu, %offs, 128, 128)
			(%gate: bf16[4, 512], %up: bf16[4, 512]) = aten.chunk.default(%gu, 2, -1)
			%act: bf16[4, 512] = aten.silu.default(%gate)
			%mid: bf16[4, 512] = aten.mul.Tensor(%act, %up)
			%out: bf16[4, 192] = vxpu.fp8_block_grouped_mm.default(%mid, %w_dn, %s_dn, %offs, 128, 128, transpose_b=true)
			return %out`)
		p, err := ShardDefineFunctionTP(req, 4)
		if err != nil {
			t.Fatalf("ShardDefineFunctionTP(ws=4): %v", err)
		}
		wantShapes := [][]int64{{2, 256, 192}, {2, 2, 2}, {2, 192, 128}, {2, 2, 1}}
		for i, want := range wantShapes {
			if !slices.Equal(p.WeightShards[i].RankShapes[0], want) {
				t.Fatalf("weight[%d] shape = %v, want %v", i, p.WeightShards[i].RankShapes[0], want)
			}
		}
		if !p.WeightShards[0].SplitHalves || !p.WeightShards[1].SplitHalves || p.WeightShards[2].SplitHalves || p.WeightShards[3].SplitHalves {
			t.Fatalf("unexpected SplitHalves flags: %+v", p.WeightShards)
		}
	})
}

func TestShardDefineFunctionTP_WhileLoopMoEGroupedMM(t *testing.T) {
	hasAR := func(ops []*pb.FunctionOp) bool {
		return slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool { return op.GetOp() == TPAllReduceSumOp })
	}

	fp4Block := parseATenGraph(t, `%x: bf16[8, 64]
		%offs: i32[4]
		bound %w_gu: i8[4, 256, 32]
		bound %s_gu: e8m0[4, 256, 2]
		bound %w_dn: i8[4, 64, 64]
		bound %s_dn: e8m0[4, 64, 4]
		%gu: bf16[8, 256] = vxpu.fp4_grouped_mm.default(%x, %w_gu, %s_gu, %offs)
		(%gate: bf16[8, 128], %up: bf16[8, 128]) = aten.chunk.default(%gu, 2, -1)
		%act: bf16[8, 128] = aten.silu.default(%gate)
		%mid: bf16[8, 128] = aten.mul.Tensor(%act, %up)
		%mid_c: bf16[8, 128] = aten.contiguous.default(%mid)
		%out: bf16[8, 64] = vxpu.fp4_grouped_mm.default(%mid_c, %w_dn, %s_dn, %offs)
		return %out`)
	loopFP4 := wrapTPWhileLoop(fp4Block, 2, false)
	fp4In := makeGroupedMMInputs(loopFP4, []float64{2, 2, 5, 8}, 8)
	fp4In[0] = testTensor{data: []float64{0}}
	for _, ws := range []int{2, 4} {
		p := assertTPPlanEquiv(t, loopFP4, ws, fp4In)
		wl := p.RankRequests[0].GetOps()[0].GetWhileLoop()
		if p.ShardedBlocks != 1 || !hasAR(wl.GetBody().GetOps()) ||
			!slices.Equal(wl.GetCond().GetSlotMeta()[2].GetShape(), []int64{4}) ||
			!slices.Equal(wl.GetCond().GetSlotMeta()[3].GetShape(), []int64{4, int64(256 / ws), 32}) ||
			!slices.Equal(wl.GetBody().GetSlotMeta()[5].GetShape(), []int64{4, 64, int64(64 / ws)}) ||
			!p.WeightShards[0].SplitHalves || !p.WeightShards[1].SplitHalves ||
			p.WeightShards[2].Dim != 2 || p.WeightShards[3].Dim != 2 {
			t.Fatalf("ws=%d unexpected FP4 grouped_mm while_loop plan: blocks=%d shards=%+v", ws, p.ShardedBlocks, p.WeightShards)
		}
	}

	fp8Block := parseATenGraph(t, testTPMoEFP8GroupedDSL)
	loopFP8 := wrapTPWhileLoop(fp8Block, 2, true)
	fp8In := makeGroupedMMInputs(loopFP8, []float64{1, 3, 3, 6}, 6)
	fp8In[0] = testTensor{data: []float64{0}}
	for _, ws := range []int{2, 4} {
		p := assertTPPlanEquiv(t, loopFP8, ws, fp8In)
		ops := p.RankRequests[0].GetOps()
		wl := ops[len(ops)-1].GetWhileLoop()
		if p.ShardedBlocks != 2 || !hasAR(ops) || !hasAR(wl.GetBody().GetOps()) ||
			!slices.Equal(wl.GetCond().GetSlotMeta()[2].GetShape(), []int64{4}) ||
			!slices.Equal(wl.GetCond().GetSlotMeta()[5].GetShape(), []int64{4, int64(8 / ws), 3}) ||
			!slices.Equal(wl.GetBody().GetSlotMeta()[7].GetShape(), []int64{4, 3, int64(4 / ws)}) ||
			!p.WeightShards[0].SplitHalves || !p.WeightShards[1].SplitHalves ||
			p.WeightShards[2].Dim != 2 || p.WeightShards[3].Dim != 2 {
			t.Fatalf("ws=%d unexpected FP8 grouped_mm while_loop plan: blocks=%d shards=%+v", ws, p.ShardedBlocks, p.WeightShards)
		}
	}
}

func TestShardDefineFunctionTP_MoEGroupedMMFailClosed(t *testing.T) {
	fp4Grouped := func(inter, numBlocks int, extra, mid, inDown, ret string) *pb.DefineFunctionRequest {
		return parseATenGraph(t, fmt.Sprintf(`%%x: bf16[8, 64]
			%%offs: i32[4]
			bound %%w_gu: i8[4, %d, 32]
			bound %%s_gu: e8m0[4, %d, 2]
			%s
			bound %%w_dn: i8[4, 64, %d]
			bound %%s_dn: e8m0[4, 64, %d]
			%%gu: bf16[8, %d] = vxpu.fp4_grouped_mm.default(%%x, %%w_gu, %%s_gu, %%offs)
			(%%gate: bf16[8, %d], %%up: bf16[8, %d]) = aten.chunk.default(%%gu, 2, -1)
			%%act: bf16[8, %d] = aten.silu.default(%%gate)
			%%mul: bf16[8, %d] = aten.mul.Tensor(%%act, %%up)
			%s
			%%mid: bf16[8, %d] = aten.contiguous.default(%s)
			%%out: bf16[8, 64] = vxpu.fp4_grouped_mm.default(%%mid, %%w_dn, %%s_dn, %%offs)
			return %s`,
			2*inter, 2*inter, extra, inter/2, numBlocks, 2*inter, inter, inter, inter, inter, mid, inter, inDown, ret))
	}
	fp8Grouped := func(inter, guBN, dnBK int, transposeB bool, ret string) *pb.DefineFunctionRequest {
		sN := (2*inter-1)/guBN + 1
		sK := (inter-1)/dnBK + 1
		tbStr := "true"
		if !transposeB {
			tbStr = "false"
		}
		return parseATenGraph(t, fmt.Sprintf(`%%x: bf16[8, 128]
			%%offs: i32[4]
			bound %%w_gu: fp8[4, %d, 128]
			bound %%s_gu: f32[4, %d, 1]
			bound %%w_dn: fp8[4, 128, %d]
			bound %%s_dn: f32[4, 1, %d]
			%%gu: bf16[8, %d] = vxpu.fp8_block_grouped_mm.default(%%x, %%w_gu, %%s_gu, %%offs, %d, 128, %s)
			(%%gate: bf16[8, %d], %%up: bf16[8, %d]) = aten.chunk.default(%%gu, 2, -1)
			%%act: bf16[8, %d] = aten.silu.default(%%gate)
			%%mid: bf16[8, %d] = aten.mul.Tensor(%%act, %%up)
			%%out: bf16[8, 128] = vxpu.fp8_block_grouped_mm.default(%%mid, %%w_dn, %%s_dn, %%offs, 128, %d, %s)
			return %s`,
			2*inter, sN, inter, sK, 2*inter, guBN, tbStr, inter, inter, inter, inter, dnBK, tbStr, ret))
	}

	for _, tc := range []struct {
		name    string
		ws      int
		wantErr string
		req     *pb.DefineFunctionRequest
	}{
		{"fp4_packed_bytes_not_divisible", 2, "fp4 packed dim", fp4Grouped(6, 2, "", "", "%mul", "%out")},
		{"fp4_scale_blocks_not_divisible", 4, "fp4 scale blocks", fp4Grouped(64, 2, "", "", "%mul", "%out")},
		{"fp4_escaping_chunk_output", 2, "no shardable", fp4Grouped(64, 4, "", "", "%mul", "%out, %gate")},
		{"fp4_unsafe_rmsnorm_between_projections", 2, "no shardable", fp4Grouped(64, 4, "bound %nw: bf16[64]", "%n: bf16[8, 64] = aten.rms_norm.default(%mul, [64], weight=%nw, eps=1e-6)", "%n", "%out")},
		// inter=192, dnBK=128 has ceil(192/128)=2 scale blocks (divisible by ws=2),
		// but local K=96 splits a 128-element scale block across ranks and must be rejected.
		{"fp8_down_proj_block_k_misaligned_despite_even_scale_blocks", 2, "fp8 scale blocks", fp8Grouped(192, 64, 128, true, "%out")},
		{"fp8_down_proj_scale_blocks_not_divisible_ws4", 4, "fp8 scale blocks", fp8Grouped(256, 128, 128, true, "%out")},
		// inter=192, dnBK=32 passes down_proj (96 % 32 == 0), while gate_up local half 96 is not divisible by guBN=128.
		{"fp8_gate_up_block_n_misaligned", 2, "fp8 gate_up scale blocks", fp8Grouped(192, 128, 32, true, "%out")},
		{"fp8_non_transposed_backward_rejected", 2, "no shardable", fp8Grouped(256, 128, 128, false, "%out")},
		{"fp8_escaping_chunk_output", 2, "no shardable", fp8Grouped(256, 128, 128, true, "%out, %gate")},
	} {
		if _, ok := newSSAGraph(tc.req); !ok {
			t.Fatalf("%s: invalid test SSA graph", tc.name)
		}
		if _, err := ShardDefineFunctionTP(tc.req, tc.ws); err == nil || !strings.Contains(err.Error(), tc.wantErr) {
			t.Errorf("%s: got err=%v, want substring %q", tc.name, err, tc.wantErr)
		}
	}
}

func TestShardDefineFunctionTP_FP8BlockLinear(t *testing.T) {
	req := parseATenGraph(t, `%x: bf16[4, 6]
		bound %w1: fp8[16, 6]
		bound %s1: f32[4, 2]
		bound %b1: bf16[16]
		bound %w3: fp8[16, 6]
		bound %s3: f32[4, 2]
		bound %w2: fp8[6, 16]
		bound %s2: f32[2, 4]
		bound %b2: bf16[6]
		%gate: bf16[4, 16] = vxpu.fp8_block_linear.default(%x, %w1, %s1, %b1, 4, 4)
		%up: bf16[4, 16] = vxpu.fp8_block_linear.default(%x, %w3, %s3, none, 4, 4)
		%act: bf16[4, 16] = aten.silu.default(%gate)
		%mid: bf16[4, 16] = aten.mul.Tensor(%act, %up)
		%out: bf16[4, 6] = vxpu.fp8_block_linear.default(%mid, %w2, %s2, %b2, 4, 4)
		return %out`)
	inputs := makeGraphInputs(req)
	wantOps := []string{fp8BlockLinearWorkerOp, fp8BlockLinearWorkerOp, "aten.silu.default", "aten.mul.Tensor", fp8BlockLinearWorkerOp, TPAllReduceSumOp, "aten.add.Tensor"}
	for _, ws := range []int{2, 4} {
		p := assertTPPlanEquiv(t, req, ws, inputs)
		n, sn := int64(16/ws), int64(4/ws)
		wantDims := []int{0, 0, 0, 0, 0, 1, 1, -1}
		wantShapes := [][]int64{{n, 6}, {sn, 2}, {n}, {n, 6}, {sn, 2}, {6, n}, {2, sn}, {6}}
		for i, wd := range wantDims {
			got := p.WeightShards[i]
			if got.Sharded != (wd >= 0) || (wd >= 0 && got.Dim != wd) || !slices.Equal(got.RankShapes[0], wantShapes[i]) {
				t.Fatalf("ws=%d weight[%d] = %+v, want dim=%d shape=%v", ws, i, got, wd, wantShapes[i])
			}
		}
		if p.ShardedBlocks != 1 || !slices.Equal(opNamesOf(p.RankRequests[0]), wantOps) {
			t.Fatalf("ws=%d blocks=%d ops=%v, want %v", ws, p.ShardedBlocks, opNamesOf(p.RankRequests[0]), wantOps)
		}
	}

	loopReq := wrapTPWhileLoop(req, 2, false)
	if p := assertTPPlanEquiv(t, loopReq, 2, makeWhileLoopInputs(loopReq)); p.ShardedBlocks != 1 ||
		!slices.Equal(p.WeightShards[1].RankShapes[0], []int64{2, 2}) || !slices.Equal(p.WeightShards[6].RankShapes[0], []int64{2, 2}) {
		t.Fatalf("while_loop FP8 plan unexpected: blocks=%d shards=%+v", p.ShardedBlocks, p.WeightShards)
	}

	// The first block has local shard size 6 with block size 8, so the sharder skips it and shards only the second block.
	mixed := parseATenGraph(t, `%x: bf16[2, 8]
		bound %uw1: fp8[12, 8]
		bound %us1: f32[2, 1]
		bound %uw2: fp8[8, 12]
		bound %us2: f32[1, 2]
		bound %aw1: fp8[16, 8]
		bound %as1: f32[4, 2]
		bound %aw2: fp8[8, 16]
		bound %as2: f32[2, 4]
		%ug: bf16[2, 12] = vxpu.fp8_block_linear.default(%x, %uw1, %us1, none, 8, 8)
		%ua: bf16[2, 12] = aten.silu.default(%ug)
		%uo: bf16[2, 8] = vxpu.fp8_block_linear.default(%ua, %uw2, %us2, none, 8, 8)
		%ag: bf16[2, 16] = vxpu.fp8_block_linear.default(%uo, %aw1, %as1, none, 4, 4)
		%aa: bf16[2, 16] = aten.silu.default(%ag)
		%out: bf16[2, 8] = vxpu.fp8_block_linear.default(%aa, %aw2, %as2, none, 4, 4)
		return %out`)
	mp := assertTPPlanEquiv(t, mixed, 2, makeGraphInputs(mixed))
	if mp.ShardedBlocks != 1 {
		t.Fatalf("mixed ShardedBlocks = %d, want 1", mp.ShardedBlocks)
	}
	for i, s := range mp.WeightShards {
		if s.Sharded != (i >= 4) {
			t.Fatalf("mixed weight[%d].Sharded = %v, want %v", i, s.Sharded, i >= 4)
		}
	}

	for _, tc := range []struct {
		bn1, bk2 int
		wantErr  string
	}{
		{3, 8, "block_k=8"},
		{8, 3, "block_n=8"},
	} {
		sN1, sK2 := (12-1)/tc.bn1+1, (12-1)/tc.bk2+1
		bad := parseATenGraph(t, fmt.Sprintf(`%%x: bf16[2, 8]
			bound %%w1: fp8[12, 8]
			bound %%s1: f32[%d, 2]
			bound %%w2: fp8[8, 12]
			bound %%s2: f32[2, %d]
			%%g: bf16[2, 12] = vxpu.fp8_block_linear.default(%%x, %%w1, %%s1, none, %d, 4)
			%%a: bf16[2, 12] = aten.silu.default(%%g)
			%%out: bf16[2, 8] = vxpu.fp8_block_linear.default(%%a, %%w2, %%s2, none, 4, %d)
			return %%out`, sN1, sK2, tc.bn1, tc.bk2))
		if _, err := ShardDefineFunctionTP(bad, 2); err == nil || !strings.Contains(err.Error(), tc.wantErr) {
			t.Errorf("bn1=%d bk2=%d: got err=%v, want substring %q", tc.bn1, tc.bk2, err, tc.wantErr)
		}
	}
}

func TestShardDefineFunctionTP_VocabParallelLMHead(t *testing.T) {
	hasAG := func(ops []*pb.FunctionOp) bool {
		return slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool { return op.GetOp() == TPAllGatherOp })
	}

	t.Run("untied_lm_head_3d_reshape", func(t *testing.T) {
		req := parseATenGraph(t, `%x: f32[6, 4]
			bound %w_lm: f32[4096, 4]
			%wt: f32[4, 4096] = aten.t.default(%w_lm)
			%mm: f32[6, 4096] = aten.mm.default(%x, %wt)
			%logits: f32[2, 3, 4096] = aten.view.default(%mm, [2, 3, 4096])
			return %logits`)
		inputs := makeGraphInputs(req)
		for _, ws := range []int{2, 4} {
			p := assertTPPlanEquiv(t, req, ws, inputs)
			ops := opNamesOf(p.RankRequests[0])
			agIdx := slices.Index(ops, TPAllGatherOp)
			if p.ShardedBlocks != 1 || agIdx <= 0 || ops[agIdx-1] != "aten.mm.default" ||
				!p.WeightShards[0].Sharded || p.WeightShards[0].Dim != 0 ||
				!slices.Equal(p.WeightShards[0].RankShapes[0], []int64{int64(4096 / ws), 4}) {
				t.Fatalf("ws=%d unexpected lm_head plan: blocks=%d ops=%v shard=%+v", ws, p.ShardedBlocks, ops, p.WeightShards[0])
			}
		}
	})

	t.Run("while_loop_decode_lm_head", func(t *testing.T) {
		stepReq := parseATenGraph(t, `%tok: i64[2]
			bound %w_emb: f32[4096, 4]
			bound %w_lm: f32[4096, 4]
			%emb: f32[2, 4] = aten.embedding.default(%w_emb, %tok)
			%wt: f32[4, 4096] = aten.t.default(%w_lm)
			%mm: f32[2, 4096] = aten.mm.default(%emb, %wt)
			%logits: f32[2, 1, 4096] = aten.view.default(%mm, [2, 1, 4096])
			%last: f32[2, 4096] = aten.select.int(%logits, 1, -1)
			%f32: f32[2, 4096] = aten.to.dtype(%last, float32)
			%next: i64[2] = aten.argmax.default(%f32, -1)
			return %next`)
		loopReq := wrapTPWhileLoop(stepReq, 2, true)
		inputs := makeWhileLoopInputs(loopReq)
		inputs[1] = testTensor{shape: []int64{2}, data: []float64{3, 7}}
		p := assertTPPlanEquiv(t, loopReq, 4, inputs)
		ops := p.RankRequests[0].GetOps()
		bodyOps := ops[len(ops)-1].GetWhileLoop().GetBody().GetOps()
		if p.ShardedBlocks != 2 || !hasAG(ops) || !hasAG(bodyOps) ||
			p.WeightShards[0].Sharded || !p.WeightShards[1].Sharded || p.WeightShards[1].Dim != 0 {
			t.Fatalf("unexpected while_loop lm_head plan: blocks=%d shards=%+v", p.ShardedBlocks, p.WeightShards)
		}
	})

	t.Run("tied_embed_tokens_and_lm_head_skipped", func(t *testing.T) {
		tiedOnly := parseATenGraph(t, `%ids: i64[2]
			bound %w_emb: f32[4096, 4]
			%emb: f32[2, 4] = aten.embedding.default(%w_emb, %ids)
			%wt: f32[4, 4096] = aten.t.default(%w_emb)
			%logits: f32[2, 4096] = aten.mm.default(%emb, %wt)
			return %logits`)
		if _, err := ShardDefineFunctionTP(tiedOnly, 2); err == nil {
			t.Fatalf("expected tied embed_tokens/lm_head alone to be skipped")
		}
		tiedWithMLP := parseATenGraph(t, `%ids: i64[2]
			bound %w_emb: f32[4096, 4]
			bound %wu: f32[8, 4]
			bound %wd: f32[4, 8]
			%emb: f32[2, 4] = aten.embedding.default(%w_emb, %ids)
			%wut: f32[4, 8] = aten.t.default(%wu)
			%up: f32[2, 8] = aten.mm.default(%emb, %wut)
			%act: f32[2, 8] = aten.silu.default(%up)
			%wdt: f32[8, 4] = aten.t.default(%wd)
			%h: f32[2, 4] = aten.mm.default(%act, %wdt)
			%wt: f32[4, 4096] = aten.t.default(%w_emb)
			%logits: f32[2, 4096] = aten.mm.default(%h, %wt)
			return %logits`)
		inputs := makeGraphInputs(tiedWithMLP)
		inputs[0] = testTensor{shape: []int64{2}, data: []float64{5, 11}}
		p := assertTPPlanEquiv(t, tiedWithMLP, 2, inputs)
		if p.ShardedBlocks != 1 || hasAG(p.RankRequests[0].GetOps()) || p.WeightShards[0].Sharded || !p.WeightShards[1].Sharded {
			t.Fatalf("tied weight unexpectedly sharded: blocks=%d shards=%+v", p.ShardedBlocks, p.WeightShards)
		}
	})

	t.Run("tied_across_while_loop_boundary_preserves_mlp_sharding", func(t *testing.T) {
		bodyMLPAndLM := parseATenGraph(t, `%x: f32[2, 4]
			bound %w_emb: f32[4096, 4]
			bound %wu: f32[8, 4]
			bound %wd: f32[4, 8]
			%wut: f32[4, 8] = aten.t.default(%wu)
			%up: f32[2, 8] = aten.mm.default(%x, %wut)
			%act: f32[2, 8] = aten.silu.default(%up)
			%wdt: f32[8, 4] = aten.t.default(%wd)
			%h: f32[2, 4] = aten.mm.default(%act, %wdt)
			%wt: f32[4, 4096] = aten.t.default(%w_emb)
			%mm: f32[2, 4096] = aten.mm.default(%h, %wt)
			%tok: i64[2] = aten.argmax.default(%mm, -1)
			return %h`)

		// Case 1 & 2: outer embedding + body lm_head, via one shared slot or two slots sharing one handle.
		for _, dupHandle := range []bool{false, true} {
			req := wrapTPWhileLoop(bodyMLPAndLM, 2, false)
			embSlot := uint32(2)
			if dupHandle {
				embSlot = uint32(len(req.GetSlotMeta()) - 2)
				req.BoundInputHandles = append(req.BoundInputHandles, req.BoundInputHandles[0])
				req.SlotMeta = slices.Insert(req.SlotMeta, int(embSlot), proto.CloneOf(req.SlotMeta[2]))
				for _, op := range req.Ops {
					visitOpValueSlots(op, func(s *uint32) bool {
						if *s >= embSlot {
							*s++
						}
						return true
					})
				}
				req.OutputSlots[0]++
			}
			// Replace dynamic input 1 (%x) with %ids: i64[2] and compute %emb = embedding(%w_emb, %ids) before the loop.
			req.SlotMeta[1] = &pb.SlotMeta{Shape: []int64{2}, Dtype: "int64"}
			embOut := uint32(len(req.GetSlotMeta()) - 2)
			wlOp := req.Ops[0]
			wlOp.WhileLoop.CarriedSlots[1] = embOut
			req.Ops = []*pb.FunctionOp{
				{Op: "aten.embedding.default", Args: []*pb.OpArg{opSlotArg(embSlot), opSlotArg(1)}},
				wlOp,
			}
			req.SlotMeta = slices.Insert(req.SlotMeta, int(embOut), &pb.SlotMeta{Shape: []int64{2, 4}, Dtype: "float32"})
			req.OutputSlots[0]++

			inputs := makeWhileLoopInputs(req)
			inputs[1] = testTensor{shape: []int64{2}, data: []float64{3, 9}}
			if dupHandle {
				inputs[embSlot] = inputs[2]
			}
			p := assertTPPlanEquiv(t, req, 2, inputs)
			bodyOps := p.RankRequests[0].GetOps()[1].GetWhileLoop().GetBody().GetOps()
			if p.ShardedBlocks != 1 || hasAG(p.RankRequests[0].GetOps()) || hasAG(bodyOps) ||
				p.WeightShards[0].Sharded || !p.WeightShards[1].Sharded || !p.WeightShards[2].Sharded ||
				(dupHandle && p.WeightShards[3].Sharded) {
				t.Fatalf("dupHandle=%v unexpected plan: blocks=%d shards=%+v", dupHandle, p.ShardedBlocks, p.WeightShards)
			}
		}

		// Case 3: outer lm_head + body embedding on one shared bound slot.
		bodyEmbAndMLP := parseATenGraph(t, `%x: f32[2, 4]
			%ids: i64[2]
			bound %w_emb: f32[4096, 4]
			bound %wu: f32[8, 4]
			bound %wd: f32[4, 8]
			%emb: f32[2, 4] = aten.embedding.default(%w_emb, %ids)
			%sum: f32[2, 4] = aten.add.Tensor(%x, %emb)
			%wut: f32[4, 8] = aten.t.default(%wu)
			%up: f32[2, 8] = aten.mm.default(%sum, %wut)
			%act: f32[2, 8] = aten.silu.default(%up)
			%wdt: f32[8, 4] = aten.t.default(%wd)
			%h: f32[2, 4] = aten.mm.default(%act, %wdt)
			return %h`)
		outerLMReq := wrapTPWhileLoop(bodyEmbAndMLP, 2, false)
		hOut := outerLMReq.OutputSlots[0]
		wtOut := uint32(len(outerLMReq.SlotMeta))
		outerLMReq.Ops = append(outerLMReq.Ops,
			&pb.FunctionOp{Op: "aten.t.default", Args: []*pb.OpArg{opSlotArg(3)}},
			&pb.FunctionOp{Op: "aten.mm.default", Args: []*pb.OpArg{opSlotArg(hOut), opSlotArg(wtOut)}},
		)
		outerLMReq.SlotMeta = append(outerLMReq.SlotMeta,
			&pb.SlotMeta{Shape: []int64{4, 4096}, Dtype: "float32"},
			&pb.SlotMeta{Shape: []int64{2, 4096}, Dtype: "float32"},
		)
		outerLMReq.OutputSlots = []uint32{wtOut + 1}
		inputs := makeWhileLoopInputs(outerLMReq)
		inputs[2] = testTensor{shape: []int64{2}, data: []float64{4, 12}}
		p := assertTPPlanEquiv(t, outerLMReq, 2, inputs)
		bodyOps := p.RankRequests[0].GetOps()[0].GetWhileLoop().GetBody().GetOps()
		if p.ShardedBlocks != 1 || hasAG(p.RankRequests[0].GetOps()) || hasAG(bodyOps) ||
			p.WeightShards[0].Sharded || !p.WeightShards[1].Sharded || !p.WeightShards[2].Sharded {
			t.Fatalf("outer lm_head + body emb unexpected plan: blocks=%d shards=%+v", p.ShardedBlocks, p.WeightShards)
		}
	})

	t.Run("small_and_non_divisible_outputs_skipped", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			v    int
			ws   int
		}{
			{"small_gate_64", 64, 2},
			{"below_threshold_2048", 2048, 2},
			{"non_divisible_4098_ws4", 4098, 4},
		} {
			req := parseATenGraph(t, fmt.Sprintf(`%%x: f32[2, 4]
				bound %%w: f32[%d, 4]
				%%wt: f32[4, %d] = aten.t.default(%%w)
				%%out: f32[2, %d] = aten.mm.default(%%x, %%wt)
				return %%out`, tc.v, tc.v, tc.v))
			if _, err := ShardDefineFunctionTP(req, tc.ws); err == nil {
				t.Errorf("%s: expected output projection to be skipped, got nil error", tc.name)
			}
		}
	})
}
