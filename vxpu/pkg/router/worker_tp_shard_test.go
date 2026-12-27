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

func evalSumDim(src testTensor, dim int) testTensor {
	outer, _ := shapeNumel(src.shape[:dim])
	inner, _ := shapeNumel(src.shape[dim+1:])
	dimSz := src.shape[dim]
	shape := slices.Concat(src.shape[:dim], src.shape[dim+1:])
	out := make([]float64, outer*inner)
	for o := range outer {
		for d := range dimSz {
			for i := range inner {
				out[o*inner+i] += src.data[(o*dimSz+d)*inner+i]
			}
		}
	}
	return testTensor{shape: shape, data: out}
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
			var out testTensor
			switch {
			case op.GetOp() == bf16IndexedMatvecWorkerOp:
				out = evalIndexedMatvec(slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], slots[r][args[2].GetValueSlot()], nil)
			case op.GetOp() == fp4IndexedMatvecWorkerOp:
				sc := slots[r][args[2].GetValueSlot()]
				out = evalIndexedMatvec(slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], slots[r][args[3].GetValueSlot()], &sc)
			case op.GetOp() == "aten.clamp.default" || op.GetOp() == "aten.clamp_min.default" || op.GetOp() == "aten.clamp_max.default":
				out = evalClamp(op, slots[r][args[0].GetValueSlot()])
			case op.GetOp() == "aten.to.dtype" || op.GetOp() == "aten._to_copy.default":
				src := slots[r][args[0].GetValueSlot()]
				out = testTensor{shape: slices.Clone(src.shape), data: slices.Clone(src.data)}
			case op.GetOp() == "aten.mul.Tensor":
				a, b := slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()]
				buf := make([]float64, len(a.data))
				last := len(a.shape) - 1
				trailingBroadcast := len(a.shape) > 0 && len(a.shape) == len(b.shape) &&
					slices.Equal(a.shape[:last], b.shape[:last]) && b.shape[last] == 1 && a.shape[last] > 1
				for i := range buf {
					bi := i % len(b.data)
					if trailingBroadcast {
						bi = i / int(a.shape[last])
					}
					buf[i] = a.data[i] * b.data[bi]
				}
				out = testTensor{shape: slices.Clone(a.shape), data: buf}
			case op.GetOp() == "aten.sum.dim_IntList":
				src := slots[r][args[0].GetValueSlot()]
				dim, _ := argNormDim(args[1].GetSequenceVal().GetItems()[0], len(src.shape))
				out = evalSumDim(src, dim)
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
			case op.GetOp() == "aten.transpose.int" && len(slots[r][args[0].GetValueSlot()].shape) == 4:
				src := slots[r][args[0].GetValueSlot()]
				b, d1, d2, d3, buf := src.shape[0], src.shape[1], src.shape[2], src.shape[3], make([]float64, len(src.data))
				for i := range b {
					for j := range d1 {
						for k := range d2 {
							copy(buf[((i*d2+k)*d1+j)*d3:((i*d2+k)*d1+j+1)*d3], src.data[((i*d1+j)*d2+k)*d3:((i*d1+j)*d2+k+1)*d3])
						}
					}
				}
				out = testTensor{shape: []int64{b, d2, d1, d3}, data: buf}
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
	nBound, nIn := len(block.GetBoundInputHandles()), int(block.GetNumInputs())+len(block.GetBoundInputHandles())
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
	numLoopIn, inv := uint32(1+nIn), make([]uint32, nBound)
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
		NumInputs: 2, BoundInputHandles: slices.Clone(block.GetBoundInputHandles()),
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

func wrapTPMoEWhileLoop(block *pb.DefineFunctionRequest, iters int64, includePrefill bool) *pb.DefineFunctionRequest {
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
	numLoopIn := uint32(1 + nIn)
	inv := make([]uint32, nIn-1)
	for i := range inv {
		inv[i] = uint32(2 + i)
	}
	bodyOps, bodyMetas := shift(1, 2)
	cond := &pb.FunctionSubgraph{
		NumInputs:   numLoopIn,
		Ops:         []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(iters)}}},
		OutputSlots: []uint32{numLoopIn},
		SlotMeta:    append(slices.Clone(inMetas), &pb.SlotMeta{Dtype: "bool"}),
	}
	body := &pb.FunctionSubgraph{
		NumInputs:   numLoopIn,
		Ops:         append([]*pb.FunctionOp{{Op: "aten.add.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(1)}}}, bodyOps...),
		OutputSlots: []uint32{numLoopIn, block.GetOutputSlots()[0] + 2},
		SlotMeta:    append(append(slices.Clone(inMetas), proto.CloneOf(stepMeta)), bodyMetas...),
	}
	outerOps, outerMetas, carriedX := []*pb.FunctionOp(nil), slices.Clone(inMetas), uint32(1)
	if includePrefill {
		preOps, preMetas := shift(1, 1)
		outerOps, outerMetas, carriedX = append(outerOps, preOps...), append(outerMetas, preMetas...), block.GetOutputSlots()[0]+1
	}
	wlStart := uint32(len(outerMetas))
	outerOps = append(outerOps, &pb.FunctionOp{WhileLoop: &pb.WhileLoopOp{
		Cond: cond, Body: body, CarriedSlots: []uint32{0, carriedX}, InvariantSlots: inv,
	}})
	outerMetas = append(outerMetas, proto.CloneOf(stepMeta), proto.CloneOf(block.GetSlotMeta()[0]))
	return &pb.DefineFunctionRequest{
		NumInputs: uint32(1 + nDyn), BoundInputHandles: slices.Clone(block.GetBoundInputHandles()),
		Ops: outerOps, OutputSlots: []uint32{wlStart + 1}, SlotMeta: outerMetas,
	}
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
	loopBF16 := wrapTPMoEWhileLoop(bf16Block, 3, false)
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

	prefillAndLoop := wrapTPMoEWhileLoop(bf16Block, 2, true)
	preIn := makeMoEGraphInputs(prefillAndLoop, 4)
	preIn[0] = testTensor{data: []float64{0}}
	pBoth := assertTPPlanEquiv(t, prefillAndLoop, 2, preIn)
	ops := pBoth.RankRequests[0].GetOps()
	if pBoth.ShardedBlocks != 2 || !hasAR(ops) || !hasAR(ops[len(ops)-1].GetWhileLoop().GetBody().GetOps()) {
		t.Fatalf("prefill+loop BF16 MoE unexpected plan: blocks=%d", pBoth.ShardedBlocks)
	}

	fp4Block := parseATenGraph(t, testTPMoEFP4DSL)
	loopFP4 := wrapTPMoEWhileLoop(fp4Block, 2, false)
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
	} {
		if _, ok := newSSAGraph(tc.req); !ok {
			t.Fatalf("%s: invalid test SSA graph", tc.name)
		}
		if _, err := ShardDefineFunctionTP(tc.req, tc.ws); err == nil || !strings.Contains(err.Error(), tc.wantErr) {
			t.Errorf("%s: got err=%v, want substring %q", tc.name, err, tc.wantErr)
		}
	}
}
