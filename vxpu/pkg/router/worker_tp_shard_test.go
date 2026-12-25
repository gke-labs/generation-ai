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
			var out testTensor
			switch {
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
				rankInputs[r][dyn+bi] = sliceTensorDim(fullInputs[dyn+bi], spec.Dim, r, worldSize)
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
