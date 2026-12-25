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
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func TestRewriteHostEmbeddings(t *testing.T) {
	const tpuV5eHBM, h100HBM = int64(16) << 30, int64(80) << 30
	// Slots: 0=ids, 1=hidden, 2=PLE (~4.7GB, pure gather), 3=tied (~768MB, LM head), 4=core (~5.4GB).
	for _, lmOp := range []string{"aten.linear.default", "aten.mm.default", "aten.addmm.default"} {
		t.Run(lmOp, func(t *testing.T) {
			ops := []*pb.FunctionOp{
				{Op: "aten.embedding.default", Args: []*pb.OpArg{slotArg(2), slotArg(0)}},
				{Op: "aten.embedding.default", Args: []*pb.OpArg{slotArg(3), slotArg(0)}},
			}
			meta := []*pb.SlotMeta{
				testSlotMeta("int64", 1, 4), testSlotMeta("bfloat16", 4, 1536),
				testSlotMeta("bfloat16", 262144, 8960), testSlotMeta("bfloat16", 262144, 1536),
				testSlotMeta("bfloat16", 65536, 40960),
				testSlotMeta("bfloat16", 1, 4, 8960), testSlotMeta("bfloat16", 1, 4, 1536),
			}
			outSlot := uint32(7)
			if lmOp == "aten.linear.default" {
				ops = append(ops, &pb.FunctionOp{Op: lmOp, Args: []*pb.OpArg{slotArg(1), slotArg(3)}})
				meta = append(meta, testSlotMeta("bfloat16", 4, 262144))
			} else {
				args := []*pb.OpArg{slotArg(1), slotArg(7)}
				if lmOp == "aten.addmm.default" {
					args = []*pb.OpArg{slotArg(1), slotArg(1), slotArg(7)}
				}
				ops = append(ops, &pb.FunctionOp{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(3)}}, &pb.FunctionOp{Op: lmOp, Args: args})
				meta = append(meta, testSlotMeta("bfloat16", 1536, 262144), testSlotMeta("bfloat16", 4, 262144))
				outSlot = 8
			}
			req := &pb.DefineFunctionRequest{
				NumInputs: 2, BoundInputHandles: []uint64{101, 102, 103},
				Ops: ops, OutputSlots: []uint32{5, 6, outSlot}, SlotMeta: meta,
			}
			orig := proto.CloneOf(req)
			for _, dev := range []string{"tpu:0", "cuda:0"} {
				got, sum := rewriteDefineFunctionForDevice(req, dev, tpuV5eHBM)
				if !proto.Equal(req, orig) || ruleCount(sum, hostEmbeddingRuleName) != 1 ||
					got.GetOps()[0].GetOp() != hostEmbeddingWorkerOp || got.GetOps()[1].GetOp() != "aten.embedding.default" {
					t.Fatalf("%s: sum=%v ops=(%q,%q)", dev, sum, got.GetOps()[0].GetOp(), got.GetOps()[1].GetOp())
				}
			}
			if got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", h100HBM); len(sum) != 0 || got != req {
				t.Fatalf("plentiful HBM unexpectedly rewrote: %v", sum)
			}
			if got, sum := rewriteDefineFunctionForDevice(req, "tpu:0", 0); len(sum) != 0 || got != req {
				t.Fatalf("unknown HBM budget unexpectedly rewrote: %v", sum)
			}
			if got, sum := rewriteDefineFunctionForDevice(req, "cpu", tpuV5eHBM); len(sum) != 0 || got != req {
				t.Fatalf("cpu unexpectedly rewrote: %v", sum)
			}
		})
	}

	t.Run("while_loop_body", func(t *testing.T) {
		req := &pb.DefineFunctionRequest{
			NumInputs: 1, BoundInputHandles: []uint64{201, 202},
			Ops: []*pb.FunctionOp{
				{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(), dtypeArg("int64")}},
				{WhileLoop: &pb.WhileLoopOp{
					CarriedSlots: []uint32{3}, InvariantSlots: []uint32{0, 1, 2},
					Cond: &pb.FunctionSubgraph{NumInputs: 4, Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(4)}}}, OutputSlots: []uint32{4}},
					Body: &pb.FunctionSubgraph{NumInputs: 4, Ops: []*pb.FunctionOp{{Op: "aten.embedding.default", Args: []*pb.OpArg{slotArg(2), slotArg(1)}}, {Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(1)}}}, OutputSlots: []uint32{5}},
				}},
			},
			OutputSlots: []uint32{4},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("int64", 1, 1), testSlotMeta("bfloat16", 262144, 8960),
				testSlotMeta("bfloat16", 65536, 40960), testSlotMeta("int64"), testSlotMeta("int64"),
			},
		}
		got, sum := rewriteDefineFunctionForDevice(req, "tpu:0", tpuV5eHBM)
		wl := got.GetOps()[1].GetWhileLoop()
		if ruleCount(sum, hostEmbeddingRuleName) != 1 || wl.GetBody().GetOps()[0].GetOp() != hostEmbeddingWorkerOp || wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS {
			t.Fatalf("sum=%v op=%q lowering=%v", sum, wl.GetBody().GetOps()[0].GetOp(), wl.GetLowering())
		}
	})
}
