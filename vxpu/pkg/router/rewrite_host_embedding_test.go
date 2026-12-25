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

	t.Run("deterministic_bound_bytes_with_duplicate_slots", func(t *testing.T) {
		small := testSlotMeta("bfloat16", 128, 64)
		large := testSlotMeta("bfloat16", 512, 64)
		other := testSlotMeta("bfloat16", 64, 64)
		wantLarge := int64(512 * 64 * 2)
		wantOther := int64(64 * 64 * 2)
		wantTotal := wantLarge + wantOther

		cases := []struct {
			name     string
			slotMeta []*pb.SlotMeta
		}{
			{"valid_then_missing", []*pb.SlotMeta{testSlotMeta("int64", 1, 1), large, nil, other}},
			{"missing_then_valid", []*pb.SlotMeta{testSlotMeta("int64", 1, 1), nil, large, other}},
			{"small_then_large", []*pb.SlotMeta{testSlotMeta("int64", 1, 1), small, large, other}},
			{"large_then_small", []*pb.SlotMeta{testSlotMeta("int64", 1, 1), large, small, other}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				req := &pb.DefineFunctionRequest{
					NumInputs:         1,
					BoundInputHandles: []uint64{301, 301, 302},
					SlotMeta:          tc.slotMeta,
				}
				bound := rootBoundInputs(req)
				for i := range 50 {
					info, total := collectHostOffloadInfo(req, bound)
					if total != wantTotal || info[301].bytes != wantLarge || info[301].is2D || info[302].bytes != wantOther || !info[302].is2D {
						t.Fatalf("iter %d: total=%d (want %d), h301=%+v, h302=%+v", i, total, wantTotal, info[301], info[302])
					}
				}
			})
		}
	})
}

func TestRewriteHostMoEOffload(t *testing.T) {
	const giB = int64(1) << 30
	t.Run("partial_vs_full_and_fit_hbm", func(t *testing.T) {
		// Slots: 0=x, 1=idx, 2=core(5GiB), 3=moe0(8GiB), 4=moe1(4GiB), 5=moe2(6GiB). Total=23GiB.
		req := &pb.DefineFunctionRequest{
			NumInputs:         2,
			BoundInputHandles: []uint64{301, 302, 303, 304},
			Ops: []*pb.FunctionOp{
				{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(3), slotArg(1)}},
				{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(4), slotArg(1)}},
				{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(5), slotArg(1)}},
			},
			OutputSlots: []uint32{6, 7, 8},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("bfloat16", 2, 4096), testSlotMeta("int64", 2, 4),
				testSlotMeta("bfloat16", 65536, 40960),
				testSlotMeta("bfloat16", 64, 16384, 4096),
				testSlotMeta("bfloat16", 64, 8192, 4096),
				testSlotMeta("bfloat16", 64, 12288, 4096),
				testSlotMeta("bfloat16", 2, 4, 16384),
				testSlotMeta("bfloat16", 2, 4, 8192),
				testSlotMeta("bfloat16", 2, 4, 12288),
			},
		}
		orig := proto.CloneOf(req)
		// Fits HBM (32 GiB * 0.85 = 27.2 GiB >= 23 GiB): no offload.
		if got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", 32*giB); len(sum) != 0 || got != req {
			t.Fatalf("fit HBM unexpectedly rewrote: %v", sum)
		}
		// Partial offload (16 GiB * 0.85 = 13.6 GiB): ranks moe0(8) > moe2(6) > moe1(4), offloads moe0+moe2 leaving 9 GiB resident.
		for _, dev := range []string{"cuda:0", "tpu:0"} {
			got, sum := rewriteDefineFunctionForDevice(req, dev, 16*giB)
			if !proto.Equal(req, orig) || ruleCount(sum, hostMoERuleName) != 2 ||
				got.GetOps()[0].GetOp() != hostBF16IndexedMatvecWorkerOp ||
				got.GetOps()[1].GetOp() != bf16IndexedMatvecWorkerOp ||
				got.GetOps()[2].GetOp() != hostBF16IndexedMatvecWorkerOp {
				t.Fatalf("%s partial: sum=%v ops=(%q,%q,%q)", dev, sum, got.GetOps()[0].GetOp(), got.GetOps()[1].GetOp(), got.GetOps()[2].GetOp())
			}
		}
		// Full offload under tight HBM (8 GiB * 0.85 = 6.8 GiB): all 3 MoE banks offloaded, leaving 5 GiB core resident.
		got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", 8*giB)
		if ruleCount(sum, hostMoERuleName) != 3 ||
			got.GetOps()[0].GetOp() != hostBF16IndexedMatvecWorkerOp ||
			got.GetOps()[1].GetOp() != hostBF16IndexedMatvecWorkerOp ||
			got.GetOps()[2].GetOp() != hostBF16IndexedMatvecWorkerOp {
			t.Fatalf("full: sum=%v ops=(%q,%q,%q)", sum, got.GetOps()[0].GetOp(), got.GetOps()[1].GetOp(), got.GetOps()[2].GetOp())
		}
		if got, sum := rewriteDefineFunctionForDevice(req, "cpu", 8*giB); len(sum) != 0 || got != req {
			t.Fatalf("cpu unexpectedly rewrote: %v", sum)
		}
	})

	t.Run("tier1_embeddings_prioritized_before_tier2_moe", func(t *testing.T) {
		// Slots: 0=tok, 1=x, 2=idx, 3=core(6GiB), 4=embed(5GiB), 5=moe0(6GiB), 6=moe1(4GiB). Total=21GiB.
		req := &pb.DefineFunctionRequest{
			NumInputs:         3,
			BoundInputHandles: []uint64{401, 402, 403, 404},
			Ops: []*pb.FunctionOp{
				{Op: "aten.embedding.default", Args: []*pb.OpArg{slotArg(4), slotArg(0)}},
				{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(5), slotArg(2)}},
				{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(6), slotArg(2)}},
			},
			OutputSlots: []uint32{7, 8, 9},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("int64", 1, 2), testSlotMeta("bfloat16", 2, 4096), testSlotMeta("int64", 2, 4),
				testSlotMeta("bfloat16", 65536, 49152),
				testSlotMeta("bfloat16", 262144, 10240),
				testSlotMeta("bfloat16", 64, 12288, 4096),
				testSlotMeta("bfloat16", 64, 8192, 4096),
				testSlotMeta("bfloat16", 1, 2, 10240),
				testSlotMeta("bfloat16", 2, 4, 12288),
				testSlotMeta("bfloat16", 2, 4, 8192),
			},
		}
		// Under 20 GiB (budget 17 GiB): offloading 5 GiB embedding leaves 16 GiB <= 17 GiB, so MoE stays on device.
		got20, sum20 := rewriteDefineFunctionForDevice(req, "cuda:0", 20*giB)
		if ruleCount(sum20, hostEmbeddingRuleName) != 1 || ruleCount(sum20, hostMoERuleName) != 0 ||
			got20.GetOps()[0].GetOp() != hostEmbeddingWorkerOp ||
			got20.GetOps()[1].GetOp() != bf16IndexedMatvecWorkerOp ||
			got20.GetOps()[2].GetOp() != bf16IndexedMatvecWorkerOp {
			t.Fatalf("20GiB: sum=%v ops=(%q,%q,%q)", sum20, got20.GetOps()[0].GetOp(), got20.GetOps()[1].GetOp(), got20.GetOps()[2].GetOp())
		}
		// Under 16 GiB (budget 13.6 GiB): embedding(5) + moe0(6) offloaded -> 10 GiB resident; moe1(4) stays on device.
		got16, sum16 := rewriteDefineFunctionForDevice(req, "cuda:0", 16*giB)
		if ruleCount(sum16, hostEmbeddingRuleName) != 1 || ruleCount(sum16, hostMoERuleName) != 1 ||
			got16.GetOps()[0].GetOp() != hostEmbeddingWorkerOp ||
			got16.GetOps()[1].GetOp() != hostBF16IndexedMatvecWorkerOp ||
			got16.GetOps()[2].GetOp() != bf16IndexedMatvecWorkerOp {
			t.Fatalf("16GiB: sum=%v ops=(%q,%q,%q)", sum16, got16.GetOps()[0].GetOp(), got16.GetOps()[1].GetOp(), got16.GetOps()[2].GetOp())
		}
	})

	t.Run("gather_bmm_rewrite_and_disqualification", func(t *testing.T) {
		// End-to-end pipeline: bf16_indexed_matvec fuses gather+bmm first, then host_moe_offload moves clean bank to CPU.
		// Slots: 0=x[2,4096], 1=idx[2,3], 2=w_clean[64,16384,4096](8GiB), 3=w_disq[64,16384,4096](8GiB).
		req := &pb.DefineFunctionRequest{
			NumInputs:         2,
			BoundInputHandles: []uint64{501, 502},
			Ops: []*pb.FunctionOp{
				{Op: "aten.repeat_interleave.self_int", Args: []*pb.OpArg{slotArg(0), intArg(3), intArg(0)}}, // 4: [6,4096]
				{Op: "aten.reshape.default", Args: []*pb.OpArg{slotArg(1), seqArg(intArg(-1))}},              // 5: [6]
				{Op: "aten.index.Tensor", Args: []*pb.OpArg{slotArg(2), seqArg(slotArg(5))}},                 // 6: [6,16384,4096]
				{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(4), intArg(-1)}},                    // 7: [6,4096,1]
				{Op: "aten.bmm.default", Args: []*pb.OpArg{slotArg(6), slotArg(7)}},                          // 8: [6,16384,1]
				{Op: "aten.squeeze.dim", Args: []*pb.OpArg{slotArg(8), intArg(-1)}},                          // 9: [6,16384]
				{Op: "aten.index_select.default", Args: []*pb.OpArg{slotArg(3), intArg(0), slotArg(5)}},      // 10: [6,16384,4096]
				{Op: "aten.bmm.default", Args: []*pb.OpArg{slotArg(10), slotArg(7)}},                         // 11: [6,16384,1]
			},
			OutputSlots: []uint32{9, 10, 11},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("bfloat16", 2, 4096), testSlotMeta("int64", 2, 3),
				testSlotMeta("bfloat16", 64, 16384, 4096), testSlotMeta("bfloat16", 64, 16384, 4096),
				testSlotMeta("bfloat16", 6, 4096), testSlotMeta("int64", 6),
				testSlotMeta("bfloat16", 6, 16384, 4096), testSlotMeta("bfloat16", 6, 4096, 1),
				testSlotMeta("bfloat16", 6, 16384, 1), testSlotMeta("bfloat16", 6, 16384),
				testSlotMeta("bfloat16", 6, 16384, 4096), testSlotMeta("bfloat16", 6, 16384, 1),
			},
		}
		got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", 12*giB)
		if ruleCount(sum, bf16IndexedMatvecRuleName) != 2 || ruleCount(sum, hostMoERuleName) != 1 {
			t.Fatalf("sum=%v, want 2 bf16_indexed_matvec and 1 host_moe_offload", sum)
		}
		var hostOps, deviceOps, gatherOps int
		for _, op := range got.GetOps() {
			switch op.GetOp() {
			case hostBF16IndexedMatvecWorkerOp:
				hostOps++
				if op.GetArgs()[1].GetValueSlot() != 2 {
					t.Fatalf("unexpected offloaded weight slot %d", op.GetArgs()[1].GetValueSlot())
				}
			case bf16IndexedMatvecWorkerOp:
				deviceOps++
				if op.GetArgs()[1].GetValueSlot() != 3 {
					t.Fatalf("unexpected device weight slot %d", op.GetArgs()[1].GetValueSlot())
				}
			case "aten.index.Tensor", "aten.index_select.default":
				gatherOps++
				if op.GetArgs()[0].GetValueSlot() != 3 {
					t.Fatalf("clean weight gather was not pruned: %v", op)
				}
			}
		}
		if hostOps != 1 || deviceOps != 1 || gatherOps != 1 {
			t.Fatalf("got hostOps=%d deviceOps=%d gatherOps=%d, want 1, 1, 1", hostOps, deviceOps, gatherOps)
		}
	})

	t.Run("while_loop_body_tpu_subgraphs", func(t *testing.T) {
		req := &pb.DefineFunctionRequest{
			NumInputs: 2, BoundInputHandles: []uint64{601, 602},
			Ops: []*pb.FunctionOp{
				{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(), dtypeArg("int64")}},
				{WhileLoop: &pb.WhileLoopOp{
					CarriedSlots: []uint32{4}, InvariantSlots: []uint32{0, 1, 2, 3},
					Cond: &pb.FunctionSubgraph{NumInputs: 5, Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(4)}}}, OutputSlots: []uint32{5}},
					Body: &pb.FunctionSubgraph{NumInputs: 5, Ops: []*pb.FunctionOp{
						{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(3), slotArg(2)}},
						{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(1)}},
					}, OutputSlots: []uint32{6}},
				}},
			},
			OutputSlots: []uint32{5},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("bfloat16", 2, 4096), testSlotMeta("int64", 2, 4),
				testSlotMeta("bfloat16", 64, 16384, 4096), testSlotMeta("bfloat16", 65536, 65536),
				testSlotMeta("int64"), testSlotMeta("int64"),
			},
		}
		got, sum := rewriteDefineFunctionForDevice(req, "tpu:0", 16*giB)
		wl := got.GetOps()[1].GetWhileLoop()
		if ruleCount(sum, hostMoERuleName) != 1 || wl.GetBody().GetOps()[0].GetOp() != hostBF16IndexedMatvecWorkerOp || wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS {
			t.Fatalf("sum=%v op=%q lowering=%v", sum, wl.GetBody().GetOps()[0].GetOp(), wl.GetLowering())
		}
	})
}

func TestRewriteHostFP4MoEOffload(t *testing.T) {
	const giB = int64(1) << 30
	t.Run("partial_vs_full_combined_bytes_and_fit_hbm", func(t *testing.T) {
		// Slots: 0=x, 1=idx, 2=core(5GiB), 3/4=fp4_0(4+0.25=4.25GiB), 5/6=fp4_1(4+2=6GiB), 7/8=fp4_2(8+0.5=8.5GiB). Total=23.75GiB.
		req := &pb.DefineFunctionRequest{
			NumInputs:         2,
			BoundInputHandles: []uint64{701, 702, 703, 704, 705, 706, 707},
			Ops: []*pb.FunctionOp{
				{Op: fp4IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(3), slotArg(4), slotArg(1)}},
				{Op: fp4IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(5), slotArg(6), slotArg(1)}},
				{Op: fp4IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(7), slotArg(8), slotArg(1)}},
			},
			OutputSlots: []uint32{9, 10, 11},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("bfloat16", 2, 8192), testSlotMeta("int64", 2, 4),
				testSlotMeta("bfloat16", 65536, 40960),
				testSlotMeta("int8", 64, 16384, 4096), testSlotMeta("float8_e8m0fnu", 64, 16384, 256),
				testSlotMeta("uint8", 64, 16384, 4096), testSlotMeta("float32", 64, 16384, 512),
				testSlotMeta("int8", 64, 32768, 4096), testSlotMeta("float8_e8m0fnu", 64, 32768, 256),
				testSlotMeta("bfloat16", 2, 4, 16384),
				testSlotMeta("bfloat16", 2, 4, 16384),
				testSlotMeta("bfloat16", 2, 4, 32768),
			},
		}
		orig := proto.CloneOf(req)
		if got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", 32*giB); len(sum) != 0 || got != req {
			t.Fatalf("fit HBM unexpectedly rewrote: %v", sum)
		}
		// 12 GiB * 0.85 = 10.2 GiB: ranks fp4_2(8.5) > fp4_1(6.0) > fp4_0(4.25), offloading fp4_2+fp4_1 to leave 9.25 GiB resident.
		for _, dev := range []string{"cuda:0", "tpu:0"} {
			got, sum := rewriteDefineFunctionForDevice(req, dev, 12*giB)
			if !proto.Equal(req, orig) || ruleCount(sum, hostMoERuleName) != 2 ||
				got.GetOps()[0].GetOp() != fp4IndexedMatvecWorkerOp ||
				got.GetOps()[1].GetOp() != hostFP4IndexedMatvecWorkerOp ||
				got.GetOps()[2].GetOp() != hostFP4IndexedMatvecWorkerOp {
				t.Fatalf("%s partial: sum=%v ops=(%q,%q,%q)", dev, sum, got.GetOps()[0].GetOp(), got.GetOps()[1].GetOp(), got.GetOps()[2].GetOp())
			}
		}
		// Full offload under 8 GiB (budget 6.8 GiB): all 3 FP4 pairs offloaded, leaving 5 GiB core resident.
		got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", 8*giB)
		if ruleCount(sum, hostMoERuleName) != 3 ||
			got.GetOps()[0].GetOp() != hostFP4IndexedMatvecWorkerOp ||
			got.GetOps()[1].GetOp() != hostFP4IndexedMatvecWorkerOp ||
			got.GetOps()[2].GetOp() != hostFP4IndexedMatvecWorkerOp {
			t.Fatalf("full: sum=%v ops=(%q,%q,%q)", sum, got.GetOps()[0].GetOp(), got.GetOps()[1].GetOp(), got.GetOps()[2].GetOp())
		}
		if got, sum := rewriteDefineFunctionForDevice(req, "cpu", 8*giB); len(sum) != 0 || got != req {
			t.Fatalf("cpu unexpectedly rewrote: %v", sum)
		}
	})

	t.Run("tier1_embeddings_prioritized_before_tier2_fp4_moe", func(t *testing.T) {
		// Slots: 0=tok, 1=x, 2=idx, 3=core(6GiB), 4=embed(5GiB), 5/6=fp4_0(6.375GiB), 7/8=fp4_1(4.25GiB). Total=21.625GiB.
		req := &pb.DefineFunctionRequest{
			NumInputs:         3,
			BoundInputHandles: []uint64{801, 802, 803, 804, 805, 806},
			Ops: []*pb.FunctionOp{
				{Op: "aten.embedding.default", Args: []*pb.OpArg{slotArg(4), slotArg(0)}},
				{Op: fp4IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(5), slotArg(6), slotArg(2)}},
				{Op: fp4IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(7), slotArg(8), slotArg(2)}},
			},
			OutputSlots: []uint32{9, 10, 11},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("int64", 1, 2), testSlotMeta("bfloat16", 2, 8192), testSlotMeta("int64", 2, 4),
				testSlotMeta("bfloat16", 65536, 49152),
				testSlotMeta("bfloat16", 262144, 10240),
				testSlotMeta("int8", 64, 24576, 4096), testSlotMeta("float8_e8m0fnu", 64, 24576, 256),
				testSlotMeta("int8", 64, 16384, 4096), testSlotMeta("float8_e8m0fnu", 64, 16384, 256),
				testSlotMeta("bfloat16", 1, 2, 10240),
				testSlotMeta("bfloat16", 2, 4, 24576),
				testSlotMeta("bfloat16", 2, 4, 16384),
			},
		}
		got20, sum20 := rewriteDefineFunctionForDevice(req, "cuda:0", 20*giB)
		if ruleCount(sum20, hostEmbeddingRuleName) != 1 || ruleCount(sum20, hostMoERuleName) != 0 ||
			got20.GetOps()[0].GetOp() != hostEmbeddingWorkerOp ||
			got20.GetOps()[1].GetOp() != fp4IndexedMatvecWorkerOp ||
			got20.GetOps()[2].GetOp() != fp4IndexedMatvecWorkerOp {
			t.Fatalf("20GiB: sum=%v ops=(%q,%q,%q)", sum20, got20.GetOps()[0].GetOp(), got20.GetOps()[1].GetOp(), got20.GetOps()[2].GetOp())
		}
		got16, sum16 := rewriteDefineFunctionForDevice(req, "cuda:0", 16*giB)
		if ruleCount(sum16, hostEmbeddingRuleName) != 1 || ruleCount(sum16, hostMoERuleName) != 1 ||
			got16.GetOps()[0].GetOp() != hostEmbeddingWorkerOp ||
			got16.GetOps()[1].GetOp() != hostFP4IndexedMatvecWorkerOp ||
			got16.GetOps()[2].GetOp() != fp4IndexedMatvecWorkerOp {
			t.Fatalf("16GiB: sum=%v ops=(%q,%q,%q)", sum16, got16.GetOps()[0].GetOp(), got16.GetOps()[1].GetOp(), got16.GetOps()[2].GetOp())
		}
	})

	t.Run("disqualified_scale_blocks_fp4_offload", func(t *testing.T) {
		req := &pb.DefineFunctionRequest{
			NumInputs:         2,
			BoundInputHandles: []uint64{901, 902, 903, 904},
			Ops: []*pb.FunctionOp{
				{Op: fp4IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(2), slotArg(3), slotArg(1)}},
				{Op: fp4IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(4), slotArg(5), slotArg(1)}},
			},
			OutputSlots: []uint32{6, 7, 5}, // slot 5 (scale of second pair) is returned -> disqualifies second pair.
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("bfloat16", 2, 8192), testSlotMeta("int64", 2, 4),
				testSlotMeta("int8", 64, 32768, 4096), testSlotMeta("float8_e8m0fnu", 64, 32768, 256),
				testSlotMeta("int8", 64, 32768, 4096), testSlotMeta("float8_e8m0fnu", 64, 32768, 256),
				testSlotMeta("bfloat16", 2, 4, 32768), testSlotMeta("bfloat16", 2, 4, 32768),
			},
		}
		got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", 8*giB)
		if ruleCount(sum, hostMoERuleName) != 1 ||
			got.GetOps()[0].GetOp() != hostFP4IndexedMatvecWorkerOp ||
			got.GetOps()[1].GetOp() != fp4IndexedMatvecWorkerOp {
			t.Fatalf("sum=%v ops=(%q,%q)", sum, got.GetOps()[0].GetOp(), got.GetOps()[1].GetOp())
		}
	})

	t.Run("while_loop_body_tpu_subgraphs", func(t *testing.T) {
		req := &pb.DefineFunctionRequest{
			NumInputs: 2, BoundInputHandles: []uint64{911, 912, 913},
			Ops: []*pb.FunctionOp{
				{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(), dtypeArg("int64")}},
				{WhileLoop: &pb.WhileLoopOp{
					CarriedSlots: []uint32{5}, InvariantSlots: []uint32{0, 1, 2, 3, 4},
					Cond: &pb.FunctionSubgraph{NumInputs: 6, Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(4)}}}, OutputSlots: []uint32{6}},
					Body: &pb.FunctionSubgraph{NumInputs: 6, Ops: []*pb.FunctionOp{
						{Op: fp4IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(3), slotArg(4), slotArg(2)}},
						{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(1)}},
					}, OutputSlots: []uint32{7}},
				}},
			},
			OutputSlots: []uint32{6},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("bfloat16", 2, 8192), testSlotMeta("int64", 2, 4),
				testSlotMeta("int8", 64, 32768, 4096), testSlotMeta("float8_e8m0fnu", 64, 32768, 256),
				testSlotMeta("bfloat16", 65536, 65536),
				testSlotMeta("int64"), testSlotMeta("int64"),
			},
		}
		got, sum := rewriteDefineFunctionForDevice(req, "tpu:0", 16*giB)
		wl := got.GetOps()[1].GetWhileLoop()
		if ruleCount(sum, hostMoERuleName) != 1 || wl.GetBody().GetOps()[0].GetOp() != hostFP4IndexedMatvecWorkerOp || wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS {
			t.Fatalf("sum=%v op=%q lowering=%v", sum, wl.GetBody().GetOps()[0].GetOp(), wl.GetLowering())
		}
	})
}
