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
				if diff := math.Abs(got[i].data[j] - w); math.IsNaN(diff) || diff > 1e-11 {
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
