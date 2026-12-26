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

func TestRewriteHostThreeTierPlacement(t *testing.T) {
	const giB = int64(1) << 30
	const (
		tierUnset    = pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED
		tierDevice   = pb.BoundWeightTier_BOUND_WEIGHT_TIER_DEVICE
		tierHostRAM  = pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM
		tierHostMMap = pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_MMAP
	)
	// Slots:
	//   0=tok[1,2], 1=x[1,4096], 2=idx[1,4]
	//   3=core(5GiB, dense), 4=bf16_moe(4GiB, E=64 -> score 16),
	//   5=fp4_w(4GiB, E=256) + 6=fp4_s(256MiB, E=256) -> 4.25GiB, score 64,
	//   7=engram(6GiB, V=262144 -> score 131072).
	// Total = 19.25 GiB.
	req := &pb.DefineFunctionRequest{
		NumInputs:         3,
		BoundInputHandles: []uint64{701, 702, 703, 704, 705},
		Ops: []*pb.FunctionOp{
			{Op: "aten.embedding.default", Args: []*pb.OpArg{slotArg(7), slotArg(0)}},
			{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(4), slotArg(2)}},
			{Op: fp4IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(5), slotArg(6), slotArg(2)}},
		},
		OutputSlots: []uint32{8, 9, 10},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("int64", 1, 2),
			testSlotMeta("bfloat16", 1, 4096),
			testSlotMeta("int64", 1, 4),
			testSlotMeta("bfloat16", 65536, 40960),         // 5 GiB dense core
			testSlotMeta("bfloat16", 64, 8192, 4096),       // 4 GiB BF16 MoE
			testSlotMeta("uint8", 256, 8192, 2048),         // 4 GiB packed FP4 weight
			testSlotMeta("float8_e8m0fnu", 256, 8192, 128), // 256 MiB FP4 scale
			testSlotMeta("bfloat16", 262144, 12288),        // 6 GiB Engram table
			testSlotMeta("bfloat16", 1, 2, 12288),
			testSlotMeta("bfloat16", 1, 4, 8192),
			testSlotMeta("bfloat16", 1, 4, 8192),
		},
	}

	t.Run("ample_hbm_keeps_all_on_device", func(t *testing.T) {
		got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", 64*giB, 64*giB)
		if len(sum) != 0 || got != req || len(got.GetBoundInputTiers()) != 0 {
			t.Fatalf("ample HBM unexpectedly rewrote: sum=%v tiers=%v", sum, got.GetBoundInputTiers())
		}
	})

	t.Run("tight_hbm_and_tight_ram_splits_three_tiers", func(t *testing.T) {
		// HBM=12GiB (limit 10.2GiB): spills Engram(6) + FP4(4.25), leaving core(5)+BF16(4)=9GiB on DEVICE.
		// RAM=8GiB (limit 6GiB, massive-sparse limit 4GiB): FP4(4.25)->HOST_RAM, Engram(6)->HOST_MMAP.
		got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", 12*giB, 8*giB)
		wantTiers := []pb.BoundWeightTier{tierUnset, tierUnset, tierHostRAM, tierHostRAM, tierHostMMap}
		if ruleCount(sum, hostEmbeddingRuleName) != 1 || ruleCount(sum, hostMoERuleName) != 1 ||
			got.GetOps()[0].GetOp() != hostEmbeddingWorkerOp ||
			got.GetOps()[1].GetOp() != bf16IndexedMatvecWorkerOp ||
			got.GetOps()[2].GetOp() != hostFP4IndexedMatvecWorkerOp ||
			!slices.Equal(got.GetBoundInputTiers(), wantTiers) {
			t.Fatalf("12GiB/8GiB: sum=%v ops=(%q,%q,%q) tiers=%v want=%v",
				sum, got.GetOps()[0].GetOp(), got.GetOps()[1].GetOp(), got.GetOps()[2].GetOp(),
				got.GetBoundInputTiers(), wantTiers)
		}

		// Tighter HBM=8GiB (limit 6.8GiB) + RAM=8GiB (limit 6GiB):
		// All 3 offloadable weights spill off DEVICE; hottest BF16(4) claims HOST_RAM,
		// while colder FP4(4.25) and Engram(6) spill to HOST_MMAP.
		gotAll, sumAll := rewriteDefineFunctionForDevice(req, "cuda:0", 8*giB, 8*giB)
		wantAllTiers := []pb.BoundWeightTier{tierUnset, tierHostRAM, tierHostMMap, tierHostMMap, tierHostMMap}
		if ruleCount(sumAll, hostEmbeddingRuleName) != 1 || ruleCount(sumAll, hostMoERuleName) != 2 ||
			gotAll.GetOps()[0].GetOp() != hostEmbeddingWorkerOp ||
			gotAll.GetOps()[1].GetOp() != hostBF16IndexedMatvecWorkerOp ||
			gotAll.GetOps()[2].GetOp() != hostFP4IndexedMatvecWorkerOp ||
			!slices.Equal(gotAll.GetBoundInputTiers(), wantAllTiers) {
			t.Fatalf("8GiB/8GiB: sum=%v ops=(%q,%q,%q) tiers=%v want=%v",
				sumAll, gotAll.GetOps()[0].GetOp(), gotAll.GetOps()[1].GetOp(), gotAll.GetOps()[2].GetOp(),
				gotAll.GetBoundInputTiers(), wantAllTiers)
		}
	})

	t.Run("tight_hbm_and_abundant_ram_places_offloads_in_host_ram", func(t *testing.T) {
		// HBM=12GiB spills Engram(6) + FP4(4.25); RAM=64GiB (massive-sparse limit 32GiB) has ample headroom -> both HOST_RAM.
		got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", 12*giB, 64*giB)
		wantTiers := []pb.BoundWeightTier{tierUnset, tierUnset, tierHostRAM, tierHostRAM, tierHostRAM}
		if ruleCount(sum, hostEmbeddingRuleName) != 1 || ruleCount(sum, hostMoERuleName) != 1 ||
			!slices.Equal(got.GetBoundInputTiers(), wantTiers) {
			t.Fatalf("12GiB/64GiB: sum=%v tiers=%v want=%v", sum, got.GetBoundInputTiers(), wantTiers)
		}
	})

	t.Run("fp4_scale_disqualification_keeps_pair_on_device", func(t *testing.T) {
		disq := proto.CloneOf(req)
		disq.OutputSlots = append(disq.OutputSlots, 6) // expose FP4 scale handle as output
		got, sum := rewriteDefineFunctionForDevice(disq, "cuda:0", 8*giB, 64*giB)
		wantTiers := []pb.BoundWeightTier{tierUnset, tierHostRAM, tierUnset, tierUnset, tierHostRAM}
		if ruleCount(sum, hostMoERuleName) != 1 || got.GetOps()[2].GetOp() != fp4IndexedMatvecWorkerOp ||
			!slices.Equal(got.GetBoundInputTiers(), wantTiers) {
			t.Fatalf("disq FP4: sum=%v op2=%q tiers=%v want=%v", sum, got.GetOps()[2].GetOp(), got.GetBoundInputTiers(), wantTiers)
		}
	})

	t.Run("while_loop_subgraph_slot_meta_scores_in_body_indices", func(t *testing.T) {
		// Two identical 4GiB 64-expert MoE banks inside a while_loop body whose expert_indices
		// are produced by in-body ops: bankA uses [4,8] (32 active -> score 2, hotter) while
		// bankB uses [1,2] (2 active -> score 32, colder). With HBM=10GiB (limit 8.5GiB) and
		// total=12GiB (core 4 + bankA 4 + bankB 4), only bankB (handle 803) should spill.
		// Handle 802 < 803 ensures tie-breaking alone would wrongly pick bankA if body SlotMeta were ignored.
		cond := &pb.FunctionSubgraph{
			NumInputs:   4,
			Ops:         []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(2)}}},
			OutputSlots: []uint32{4},
		}
		body := &pb.FunctionSubgraph{
			NumInputs: 4, // 0=step(carried), 1=x, 2=bankA(802), 3=bankB(803)
			Ops: []*pb.FunctionOp{
				{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(4), intArg(8)), dtypeArg("int64")}}, // 4: hot idx [4,8]
				{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(1), intArg(2)), dtypeArg("int64")}}, // 5: cold idx [1,2]
				{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(2), slotArg(4)}},         // 6: bankA
				{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(3), slotArg(5)}},         // 7: bankB
				{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(1)}},                              // 8: step+1
			},
			OutputSlots: []uint32{8},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("int64"),
				testSlotMeta("bfloat16", 1, 4096),
				testSlotMeta("bfloat16", 64, 8192, 4096),
				testSlotMeta("bfloat16", 64, 8192, 4096),
				testSlotMeta("int64", 4, 8),
				testSlotMeta("int64", 1, 2),
				testSlotMeta("bfloat16", 4, 8, 8192),
				testSlotMeta("bfloat16", 1, 2, 8192),
				testSlotMeta("int64"),
			},
		}
		loopReq := &pb.DefineFunctionRequest{
			NumInputs:         1,
			BoundInputHandles: []uint64{801, 802, 803},
			Ops: []*pb.FunctionOp{
				{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(), dtypeArg("int64")}}, // 4: step
				{WhileLoop: &pb.WhileLoopOp{
					CarriedSlots: []uint32{4}, InvariantSlots: []uint32{0, 2, 3}, Cond: cond, Body: body,
				}},
			},
			OutputSlots: []uint32{5},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("bfloat16", 1, 4096),
				testSlotMeta("bfloat16", 65536, 32768),   // 4 GiB dense core (801)
				testSlotMeta("bfloat16", 64, 8192, 4096), // 4 GiB bankA (802)
				testSlotMeta("bfloat16", 64, 8192, 4096), // 4 GiB bankB (803)
				testSlotMeta("int64"),
				testSlotMeta("int64"),
			},
		}
		got, sum := rewriteDefineFunctionForDevice(loopReq, "cuda:0", 10*giB, 16*giB)
		gotBody := got.GetOps()[1].GetWhileLoop().GetBody().GetOps()
		wantTiers := []pb.BoundWeightTier{tierUnset, tierUnset, tierHostRAM}
		if ruleCount(sum, hostMoERuleName) != 1 ||
			gotBody[2].GetOp() != bf16IndexedMatvecWorkerOp ||
			gotBody[3].GetOp() != hostBF16IndexedMatvecWorkerOp ||
			!slices.Equal(got.GetBoundInputTiers(), wantTiers) {
			t.Fatalf("in-body meta: sum=%v ops=(%q,%q) tiers=%v want=%v",
				sum, gotBody[2].GetOp(), gotBody[3].GetOp(), got.GetBoundInputTiers(), wantTiers)
		}
	})

	t.Run("preserves_caller_tiers_preexisting_host_ops_and_malformed_tiers", func(t *testing.T) {
		// Bound handles:
		//   901: pre-existing vxpu.host_embedding.default with UNSPECIFIED tier -> must stay UNSPECIFIED (not DEVICE)
		//   902: pre-existing vxpu.host_embedding.default pinned HOST_RAM -> must keep HOST_RAM
		//   903: offloadable BF16 MoE bank pinned DEVICE by caller -> must stay DEVICE and not rewrite
		//   904: offloadable Engram table with UNSPECIFIED tier -> rewritten to host_embedding + HOST_MMAP
		mixed := &pb.DefineFunctionRequest{
			NumInputs:         3,
			BoundInputHandles: []uint64{901, 902, 903, 904},
			BoundInputTiers:   []pb.BoundWeightTier{tierUnset, tierHostRAM, tierDevice, tierUnset},
			Ops: []*pb.FunctionOp{
				{Op: hostEmbeddingWorkerOp, Args: []*pb.OpArg{slotArg(3), slotArg(0)}},
				{Op: hostEmbeddingWorkerOp, Args: []*pb.OpArg{slotArg(4), slotArg(0)}},
				{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(5), slotArg(2)}},
				{Op: "aten.embedding.default", Args: []*pb.OpArg{slotArg(6), slotArg(0)}},
			},
			OutputSlots: []uint32{7, 8, 9, 10},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("int64", 1, 2),
				testSlotMeta("bfloat16", 1, 4096),
				testSlotMeta("int64", 1, 4),
				testSlotMeta("bfloat16", 262144, 4096),   // 901: 2 GiB pre-existing host embed
				testSlotMeta("bfloat16", 262144, 4096),   // 902: 2 GiB caller HOST_RAM
				testSlotMeta("bfloat16", 64, 8192, 4096), // 903: 4 GiB caller DEVICE pin
				testSlotMeta("bfloat16", 262144, 12288),  // 904: 6 GiB Engram
				testSlotMeta("bfloat16", 1, 2, 4096),
				testSlotMeta("bfloat16", 1, 2, 4096),
				testSlotMeta("bfloat16", 1, 4, 8192),
				testSlotMeta("bfloat16", 1, 2, 12288),
			},
		}
		got, sum := rewriteDefineFunctionForDevice(mixed, "cuda:0", 8*giB, 8*giB)
		wantTiers := []pb.BoundWeightTier{tierUnset, tierHostRAM, tierDevice, tierHostMMap}
		if ruleCount(sum, hostEmbeddingRuleName) != 1 || ruleCount(sum, hostMoERuleName) != 0 ||
			got.GetOps()[2].GetOp() != bf16IndexedMatvecWorkerOp ||
			got.GetOps()[3].GetOp() != hostEmbeddingWorkerOp ||
			!slices.Equal(got.GetBoundInputTiers(), wantTiers) {
			t.Fatalf("caller tiers: sum=%v ops=(%q,%q) tiers=%v want=%v",
				sum, got.GetOps()[2].GetOp(), got.GetOps()[3].GetOp(), got.GetBoundInputTiers(), wantTiers)
		}

		// Malformed BoundInputTiers (wrong length) must pass through untouched for worker validation.
		bad := proto.CloneOf(mixed)
		bad.BoundInputTiers = []pb.BoundWeightTier{tierHostRAM}
		if gotBad, sumBad := rewriteDefineFunctionForDevice(bad, "cuda:0", 8*giB, 8*giB); len(sumBad) != 0 || gotBad != bad {
			t.Fatalf("malformed BoundInputTiers unexpectedly rewrote: sum=%v tiers=%v", sumBad, gotBad.GetBoundInputTiers())
		}
	})

	t.Run("caller_pinned_host_tiers_account_for_hbm_and_host_ram_budgets", func(t *testing.T) {
		// HBM=10GiB (limit 8.5GiB): 4GiB core + 4GiB UNSPECIFIED BF16 MoE = 8GiB on DEVICE,
		// plus a 6GiB caller-pinned HOST_MMAP table. Because the 6GiB table is already off DEVICE,
		// resident HBM is 8GiB <= 8.5GiB and the BF16 MoE bank must NOT spill.
		hbmPinned := &pb.DefineFunctionRequest{
			NumInputs:         3,
			BoundInputHandles: []uint64{951, 952, 953},
			BoundInputTiers:   []pb.BoundWeightTier{tierUnset, tierUnset, tierHostMMap},
			Ops: []*pb.FunctionOp{
				{Op: bf16IndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(1), slotArg(4), slotArg(2)}},
				{Op: hostEmbeddingWorkerOp, Args: []*pb.OpArg{slotArg(5), slotArg(0)}},
			},
			OutputSlots: []uint32{6, 7},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("int64", 1, 2),
				testSlotMeta("bfloat16", 1, 4096),
				testSlotMeta("int64", 1, 4),
				testSlotMeta("bfloat16", 65536, 32768),   // 951: 4 GiB dense core
				testSlotMeta("bfloat16", 64, 8192, 4096), // 952: 4 GiB BF16 MoE
				testSlotMeta("bfloat16", 262144, 12288),  // 953: 6 GiB caller HOST_MMAP
				testSlotMeta("bfloat16", 1, 4, 8192),
				testSlotMeta("bfloat16", 1, 2, 12288),
			},
		}
		if got, sum := rewriteDefineFunctionForDevice(hbmPinned, "cuda:0", 10*giB, 16*giB); len(sum) != 0 || got != hbmPinned {
			t.Fatalf("caller HOST_MMAP counted against HBM: sum=%v tiers=%v", sum, got.GetBoundInputTiers())
		}

		// HBM=8GiB (limit 6.8GiB) + RAM=8GiB (limit 6GiB): 4GiB core + 4GiB BF16 MoE (8GiB > 6.8GiB)
		// forces BF16 MoE to offload, while a 5GiB caller-pinned HOST_RAM table already consumes 5GiB
		// of host RAM (5 + 4 = 9GiB > 6GiB), so BF16 MoE must spill to HOST_MMAP instead of HOST_RAM.
		ramPinned := proto.CloneOf(hbmPinned)
		ramPinned.BoundInputTiers = []pb.BoundWeightTier{tierUnset, tierUnset, tierHostRAM}
		ramPinned.SlotMeta[5] = testSlotMeta("bfloat16", 262144, 10240) // 5 GiB caller HOST_RAM
		got, sum := rewriteDefineFunctionForDevice(ramPinned, "cuda:0", 8*giB, 8*giB)
		wantTiers := []pb.BoundWeightTier{tierUnset, tierHostMMap, tierHostRAM}
		if ruleCount(sum, hostMoERuleName) != 1 ||
			got.GetOps()[0].GetOp() != hostBF16IndexedMatvecWorkerOp ||
			!slices.Equal(got.GetBoundInputTiers(), wantTiers) {
			t.Fatalf("caller HOST_RAM budget: sum=%v op0=%q tiers=%v want=%v",
				sum, got.GetOps()[0].GetOp(), got.GetBoundInputTiers(), wantTiers)
		}
	})
}
