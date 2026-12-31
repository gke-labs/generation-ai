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
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type csa2DecodeTestOpts struct {
	b, s, h, d, ropeDim, win, maxCache int64
	qDtype, kDtype, cacheDtype         string
	cosSinDtype, weightDtype           string
	scale, eps                         float64
	useFusedRMSNorm                    bool
	useTensorScalarOps                 bool
	useSelectUnbind                    bool
	useCatStack                        bool
	usePreFusedCSA2                    bool
	readCopyOut                        bool
	elideKVCast                        bool
	narrowWeightCast                   bool
	narrowCosSinCast                   bool
	commuteRopeWithAlias               bool
	elideWin1PosArith                  bool
	perBatchWeightView                 bool
	snapshotMutatedPos                 bool
	zeroCenteredKNorm                  bool
	wrongKNormPow                      bool
	negativeEps                        bool
	aliasKFromCache                    bool
	skipInverseSign                    bool
	wrongClampMax                      bool
	wrongWinOffset                     bool
	addAttnMask                        bool
	addCompRows                        bool
	extraInterveningCopy               bool
	extraCacheRead                     bool
	mismatchedQCos                     bool
	mismatchedValidPos                 bool
	exportSlot                         string
	provID                             uint32
}

func defaultCSA2DecodeOpts() csa2DecodeTestOpts {
	return csa2DecodeTestOpts{
		b: 1, s: 1, h: 16, d: 128, ropeDim: 64, win: 128, maxCache: 256,
		qDtype: "bfloat16", kDtype: "bfloat16", cacheDtype: "bfloat16",
		cosSinDtype: "float32", weightDtype: "bfloat16",
		scale: 1.0 / math.Sqrt(128), eps: 1e-6,
	}
}

type csa2DecodeInputs struct {
	q, k, kvNormWeight, cos, sin, kvCache, cachePos, attnSink uint32
	extraCos, extraPos, attnMask, compRows, compValid         uint32
	dummyBuf                                                  uint32
}

func buildCSA2DecodeBlock(b *gqaGraphBuilder, in csa2DecodeInputs, opt csa2DecodeTestOpts) (uint32, map[string]uint32) {
	exported := make(map[string]uint32)
	half, nonRope := opt.ropeDim/2, opt.d-opt.ropeDim
	qShape, kShape := []int64{opt.b, opt.s, opt.h, opt.d}, []int64{opt.b, opt.s, opt.d}

	emitOp := func(op string, meta *pb.SlotMeta, args []*pb.OpArg, kwargs ...*pb.NamedOpArg) uint32 {
		s := b.op(op, meta, args, kwargs...)
		if opt.provID != 0 {
			b.req.Ops[len(b.req.Ops)-1].ProvenanceId = opt.provID
		}
		return s
	}

	posSrc := in.cachePos
	if opt.snapshotMutatedPos {
		// Snapshot int32 cache_pos -> int64, then mutate cache_pos in place before attention.
		posSrc = emitOp("aten._to_copy.default", testSlotMeta("int64", opt.s), []*pb.OpArg{slotArg(in.cachePos)},
			&pb.NamedOpArg{Name: "dtype", Value: dtArg("int64")})
		_ = emitOp("aten.add_.Scalar", testSlotMeta("int32", opt.s), []*pb.OpArg{slotArg(in.cachePos), intArg(1)})
		exported["pos_snapshot"] = posSrc
	}

	// Optionally narrow fp32 cos/sin -> bf16 before promoting back to fp32 in RoPE.
	cosSrc, sinSrc, cosSinDtype := in.cos, in.sin, opt.cosSinDtype
	if opt.narrowCosSinCast {
		cosSrc = emitOp("aten._to_copy.default", testSlotMeta("bfloat16", 1, opt.s, half), []*pb.OpArg{slotArg(in.cos)},
			&pb.NamedOpArg{Name: "dtype", Value: dtArg("bfloat16")})
		sinSrc = emitOp("aten._to_copy.default", testSlotMeta("bfloat16", 1, opt.s, half), []*pb.OpArg{slotArg(in.sin)},
			&pb.NamedOpArg{Name: "dtype", Value: dtArg("bfloat16")})
		cosSinDtype = "bfloat16"
		exported["cos_narrow"] = cosSrc
		exported["sin_narrow"] = sinSrc
	}

	emitTailRope := func(x uint32, rank int, dtype string, cosSlot, sinSlot uint32, inverse bool) uint32 {
		prefix := []int64{opt.b, opt.s}
		if rank == 4 {
			prefix = append(prefix, opt.h)
		}
		rotShape := append(slices.Clone(prefix), opt.ropeDim)
		pairShape := append(slices.Clone(prefix), half, 2)
		halfShape := append(slices.Clone(prefix), half)
		unsqHalfShape := append(slices.Clone(prefix), half, 1)

		var head uint32
		tail := x
		if opt.ropeDim < opt.d {
			head = emitOp("aten.slice.Tensor", testSlotMeta(dtype, append(slices.Clone(prefix), nonRope)...), []*pb.OpArg{
				slotArg(x), intArg(int64(rank - 1)), intArg(0), intArg(nonRope), intArg(1),
			})
			tail = emitOp("aten.slice.Tensor", testSlotMeta(dtype, rotShape...), []*pb.OpArg{
				slotArg(x), intArg(int64(rank - 1)), intArg(nonRope), intArg(opt.d), intArg(1),
			})
		}
		tailF := tail
		if dtype != "float32" {
			tailF = emitOp("aten._to_copy.default", testSlotMeta("float32", rotShape...), []*pb.OpArg{slotArg(tail)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg("float32")})
		}
		pair := emitOp("aten.reshape.default", testSlotMeta("float32", pairShape...), []*pb.OpArg{slotArg(tailF), intSeqArg(pairShape...)})
		var x0, x1 uint32
		if opt.useSelectUnbind {
			x0 = emitOp("aten.select.int", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(pair), intArg(-1), intArg(0)})
			x1 = emitOp("aten.select.int", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(pair), intArg(-1), intArg(1)})
		} else {
			outs := b.opMulti("aten.unbind.int", []*pb.SlotMeta{testSlotMeta("float32", halfShape...), testSlotMeta("float32", halfShape...)},
				[]*pb.OpArg{slotArg(pair), intArg(-1)})
			x0, x1 = outs[0], outs[1]
		}
		c, s := cosSlot, sinSlot
		if inverse {
			s = emitOp("aten.neg.default", testSlotMeta(cosSinDtype, 1, opt.s, half), []*pb.OpArg{slotArg(s)})
		}
		if cosSinDtype != "float32" {
			c = emitOp("aten._to_copy.default", testSlotMeta("float32", 1, opt.s, half), []*pb.OpArg{slotArg(c)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg("float32")})
			s = emitOp("aten._to_copy.default", testSlotMeta("float32", 1, opt.s, half), []*pb.OpArg{slotArg(s)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg("float32")})
		}
		if rank == 4 {
			c = emitOp("aten.unsqueeze.default", testSlotMeta("float32", 1, opt.s, 1, half), []*pb.OpArg{slotArg(c), intArg(-2)})
			s = emitOp("aten.unsqueeze.default", testSlotMeta("float32", 1, opt.s, 1, half), []*pb.OpArg{slotArg(s), intArg(-2)})
		}
		var x0c, x1s, x0s, x1c uint32
		if opt.commuteRopeWithAlias {
			x0 = emitOp("aten.alias.default", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(x0)})
			x1 = emitOp("aten.alias.default", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(x1)})
			x0c = emitOp("aten.mul.Tensor", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(c), slotArg(x0)})
			x1s = emitOp("aten.mul.Tensor", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(s), slotArg(x1)})
			x0s = emitOp("aten.mul.Tensor", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(x0), slotArg(s)})
			x1c = emitOp("aten.mul.Tensor", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(x1), slotArg(c)})
		} else {
			x0c = emitOp("aten.mul.Tensor", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(x0), slotArg(c)})
			x1s = emitOp("aten.mul.Tensor", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(x1), slotArg(s)})
			x0s = emitOp("aten.mul.Tensor", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(x0), slotArg(s)})
			x1c = emitOp("aten.mul.Tensor", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(x1), slotArg(c)})
		}
		r0 := emitOp("aten.sub.Tensor", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(x0c), slotArg(x1s)})
		r1 := emitOp("aten.add.Tensor", testSlotMeta("float32", halfShape...), []*pb.OpArg{slotArg(x0s), slotArg(x1c)})

		var stk uint32
		if opt.useCatStack {
			u0 := emitOp("aten.unsqueeze.default", testSlotMeta("float32", unsqHalfShape...), []*pb.OpArg{slotArg(r0), intArg(-1)})
			u1 := emitOp("aten.unsqueeze.default", testSlotMeta("float32", unsqHalfShape...), []*pb.OpArg{slotArg(r1), intArg(-1)})
			stk = emitOp("aten.cat.default", testSlotMeta("float32", pairShape...), []*pb.OpArg{seqArg(slotArg(u0), slotArg(u1)), intArg(-1)})
		} else {
			stk = emitOp("aten.stack.default", testSlotMeta("float32", pairShape...), []*pb.OpArg{seqArg(slotArg(r0), slotArg(r1)), intArg(-1)})
		}
		flat := emitOp("aten.flatten.using_ints", testSlotMeta("float32", rotShape...), []*pb.OpArg{slotArg(stk), intArg(-2)})
		rot := flat
		if dtype != "float32" {
			rot = emitOp("aten._to_copy.default", testSlotMeta(dtype, rotShape...), []*pb.OpArg{slotArg(flat)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg(dtype)})
		}
		if opt.ropeDim == opt.d {
			return rot
		}
		return emitOp("aten.cat.default", testSlotMeta(dtype, append(slices.Clone(prefix), opt.d)...), []*pb.OpArg{
			seqArg(slotArg(head), slotArg(rot)), intArg(-1),
		})
	}

	qCos := cosSrc
	if opt.mismatchedQCos {
		qCos = in.extraCos
	}
	qRope := emitTailRope(in.q, 4, opt.qDtype, qCos, sinSrc, false)
	exported["q_rope"] = qRope

	var kNorm uint32
	if opt.useFusedRMSNorm {
		wArg := in.kvNormWeight
		if opt.weightDtype != opt.kDtype {
			wArg = emitOp("aten._to_copy.default", testSlotMeta(opt.kDtype, opt.d), []*pb.OpArg{slotArg(wArg)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg(opt.kDtype)})
		}
		kNorm = emitOp("aten.rms_norm.default", testSlotMeta(opt.kDtype, kShape...), []*pb.OpArg{
			slotArg(in.k), intSeqArg(opt.d), slotArg(wArg), fltArg(opt.eps),
		})
	} else {
		kInput := in.k
		if opt.aliasKFromCache {
			kInput = emitOp("aten.slice.Tensor", testSlotMeta(opt.kDtype, opt.b, opt.s, opt.d), []*pb.OpArg{
				slotArg(in.kvCache), intArg(1), intArg(0), intArg(opt.s), intArg(1),
			})
		}
		kh := kInput
		if opt.kDtype != "float32" {
			kh = emitOp("aten._to_copy.default", testSlotMeta("float32", kShape...), []*pb.OpArg{slotArg(kInput)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg("float32")})
		}
		powExp := int64(2)
		if opt.wrongKNormPow {
			powExp = 3
		}
		sq := emitOp("aten.pow.Tensor_Scalar", testSlotMeta("float32", kShape...), []*pb.OpArg{slotArg(kh), intArg(powExp)})
		mean := emitOp("aten.mean.dim", testSlotMeta("float32", opt.b, opt.s, 1), []*pb.OpArg{slotArg(sq), intSeqArg(-1), boolArg(true)})
		epsVal := opt.eps
		if opt.negativeEps {
			epsVal = -1e-6
		}
		addEpsOp := "aten.add.Scalar"
		if opt.useTensorScalarOps {
			addEpsOp = "aten.add.Tensor"
		}
		varEps := emitOp(addEpsOp, testSlotMeta("float32", opt.b, opt.s, 1), []*pb.OpArg{slotArg(mean), fltArg(epsVal)})
		inv := emitOp("aten.rsqrt.default", testSlotMeta("float32", opt.b, opt.s, 1), []*pb.OpArg{slotArg(varEps)})
		normed := emitOp("aten.mul.Tensor", testSlotMeta("float32", kShape...), []*pb.OpArg{slotArg(kh), slotArg(inv)})
		wf := in.kvNormWeight
		wDtype := opt.weightDtype
		if opt.narrowWeightCast {
			wf = emitOp("aten._to_copy.default", testSlotMeta("bfloat16", opt.d), []*pb.OpArg{slotArg(wf)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg("bfloat16")})
			wDtype = "bfloat16"
			exported["weight_narrow"] = wf
		}
		if wDtype != "float32" {
			wf = emitOp("aten._to_copy.default", testSlotMeta("float32", opt.d), []*pb.OpArg{slotArg(wf)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg("float32")})
		}
		if opt.perBatchWeightView {
			wf = emitOp("aten.view.default", testSlotMeta("float32", opt.b, 1, 1), []*pb.OpArg{slotArg(wf), intSeqArg(opt.b, 1, 1)})
		}
		if opt.zeroCenteredKNorm {
			wf = emitOp("aten.add.Scalar", testSlotMeta("float32", opt.d), []*pb.OpArg{slotArg(wf), fltArg(1.0)})
		}
		scaled := emitOp("aten.mul.Tensor", testSlotMeta("float32", kShape...), []*pb.OpArg{slotArg(normed), slotArg(wf)})
		kNorm = scaled
		if opt.kDtype != "float32" {
			kNorm = emitOp("aten._to_copy.default", testSlotMeta(opt.kDtype, kShape...), []*pb.OpArg{slotArg(scaled)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg(opt.kDtype)})
		}
	}
	exported["k_norm"] = kNorm

	kvCur := emitTailRope(kNorm, 3, opt.kDtype, cosSrc, sinSrc, false)
	exported["kv_cur"] = kvCur
	kvCurCast := kvCur
	if !opt.elideKVCast || opt.kDtype != opt.cacheDtype {
		kvCurCast = emitOp("aten._to_copy.default", testSlotMeta(opt.cacheDtype, kShape...), []*pb.OpArg{slotArg(kvCur)},
			&pb.NamedOpArg{Name: "dtype", Value: dtArg(opt.cacheDtype)})
	}
	copyOut := emitOp("aten.index_copy_.default", testSlotMeta(opt.cacheDtype, opt.b, opt.maxCache, opt.d), []*pb.OpArg{
		slotArg(in.kvCache), intArg(1), slotArg(posSrc), slotArg(kvCurCast),
	})
	exported["copy_out"] = copyOut

	if opt.extraInterveningCopy {
		_ = emitOp("aten.copy_.default", testSlotMeta("float32", 4), []*pb.OpArg{slotArg(in.dummyBuf), slotArg(in.dummyBuf)})
	}
	if opt.extraCacheRead {
		exported["cache_read"] = emitOp("aten.slice.Tensor", testSlotMeta(opt.cacheDtype, opt.b, 1, opt.d), []*pb.OpArg{
			slotArg(in.kvCache), intArg(1), intArg(0), intArg(1), intArg(1),
		})
	}

	var winPos uint32
	if opt.elideWin1PosArith {
		winPos = emitOp("aten.unsqueeze.default", testSlotMeta("int64", opt.s, 1), []*pb.OpArg{slotArg(posSrc), intArg(-1)})
	} else {
		winOffsets := emitOp("aten.arange.default", testSlotMeta("int64", opt.win), []*pb.OpArg{intArg(opt.win)},
			&pb.NamedOpArg{Name: "dtype", Value: dtArg("int64")})
		cpUnsq1 := emitOp("aten.unsqueeze.default", testSlotMeta("int64", opt.s, 1), []*pb.OpArg{slotArg(posSrc), intArg(-1)})
		winSubOff := opt.win - 1
		if opt.wrongWinOffset {
			winSubOff = opt.win
		}
		subOffOp := "aten.sub.Scalar"
		if opt.useTensorScalarOps {
			subOffOp = "aten.sub.Tensor"
		}
		cpSub := emitOp(subOffOp, testSlotMeta("int64", opt.s, 1), []*pb.OpArg{slotArg(cpUnsq1), intArg(winSubOff)})
		winPos = emitOp("aten.add.Tensor", testSlotMeta("int64", opt.s, opt.win), []*pb.OpArg{slotArg(cpSub), slotArg(winOffsets)})
	}
	exported["win_pos"] = winPos

	geZeroOp := "aten.ge.Scalar"
	if opt.useTensorScalarOps {
		geZeroOp = "aten.ge.Tensor"
	}
	geZero := emitOp(geZeroOp, testSlotMeta("bool", opt.s, opt.win), []*pb.OpArg{slotArg(winPos), intArg(0)})
	validPosSrc := posSrc
	if opt.mismatchedValidPos {
		validPosSrc = in.extraPos
	}
	cpUnsq2 := emitOp("aten.unsqueeze.default", testSlotMeta("int64", opt.s, 1), []*pb.OpArg{slotArg(validPosSrc), intArg(-1)})
	leCP := emitOp("aten.le.Tensor", testSlotMeta("bool", opt.s, opt.win), []*pb.OpArg{slotArg(winPos), slotArg(cpUnsq2)})
	valid2D := emitOp("aten.bitwise_and.Tensor", testSlotMeta("bool", opt.s, opt.win), []*pb.OpArg{slotArg(geZero), slotArg(leCP)})
	valid3D := emitOp("aten.unsqueeze.default", testSlotMeta("bool", 1, opt.s, opt.win), []*pb.OpArg{slotArg(valid2D), intArg(0)})
	winValid := emitOp("aten.expand.default", testSlotMeta("bool", opt.b, opt.s, opt.win), []*pb.OpArg{slotArg(valid3D), intSeqArg(opt.b, -1, -1)})
	exported["win_valid"] = winValid

	if opt.addAttnMask {
		winValid = emitOp("aten.bitwise_and.Tensor", testSlotMeta("bool", opt.b, opt.s, opt.win), []*pb.OpArg{slotArg(winValid), slotArg(in.attnMask)})
	}

	clampMax := opt.maxCache - 1
	if opt.wrongClampMax {
		clampMax = opt.maxCache - 2
	}
	clamped := emitOp("aten.clamp.default", testSlotMeta("int64", opt.s, opt.win), []*pb.OpArg{slotArg(winPos), intArg(0), intArg(clampMax)})
	flatIdx := emitOp("aten.reshape.default", testSlotMeta("int64", opt.s*opt.win), []*pb.OpArg{slotArg(clamped), intSeqArg(-1)})
	selSrc := in.kvCache
	if opt.readCopyOut {
		selSrc = copyOut
	}
	gathered := emitOp("aten.index_select.default", testSlotMeta(opt.cacheDtype, opt.b, opt.s*opt.win, opt.d), []*pb.OpArg{
		slotArg(selSrc), intArg(1), slotArg(flatIdx),
	})
	winRows := emitOp("aten.view.default", testSlotMeta(opt.cacheDtype, opt.b, opt.s, opt.win, opt.d), []*pb.OpArg{
		slotArg(gathered), intSeqArg(opt.b, opt.s, opt.win, opt.d),
	})
	exported["win_rows"] = winRows

	rowsSlot, validSlot, tLen := winRows, winValid, opt.win
	if opt.addCompRows {
		tLen = opt.win + 8
		rowsSlot = emitOp("aten.cat.default", testSlotMeta(opt.cacheDtype, opt.b, opt.s, tLen, opt.d), []*pb.OpArg{
			seqArg(slotArg(winRows), slotArg(in.compRows)), intArg(2),
		})
		validSlot = emitOp("aten.cat.default", testSlotMeta("bool", opt.b, opt.s, tLen), []*pb.OpArg{
			seqArg(slotArg(winValid), slotArg(in.compValid)), intArg(2),
		})
	}

	var oCore uint32
	if opt.usePreFusedCSA2 {
		oCore = emitOp(csa2AttentionWorkerOp, testSlotMeta(opt.qDtype, qShape...), []*pb.OpArg{
			slotArg(qRope), slotArg(rowsSlot), slotArg(validSlot), slotArg(in.attnSink), fltArg(opt.scale),
		})
	} else {
		rowsF := rowsSlot
		if opt.cacheDtype != "float32" {
			rowsF = emitOp("aten._to_copy.default", testSlotMeta("float32", opt.b, opt.s, tLen, opt.d), []*pb.OpArg{slotArg(rowsSlot)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg("float32")})
		}
		qF := qRope
		if opt.qDtype != "float32" {
			qF = emitOp("aten._to_copy.default", testSlotMeta("float32", qShape...), []*pb.OpArg{slotArg(qRope)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg("float32")})
		}
		scoresRaw := emitOp("aten.einsum.default", testSlotMeta("float32", opt.b, opt.s, opt.h, tLen), []*pb.OpArg{
			{Kind: &pb.OpArg_StringVal{StringVal: "bmhd,bmtd->bmht"}},
			seqArg(slotArg(qF), slotArg(rowsF)),
		})
		scScaled := emitOp("aten.mul.Scalar", testSlotMeta("float32", opt.b, opt.s, opt.h, tLen), []*pb.OpArg{slotArg(scoresRaw), fltArg(opt.scale)})
		valid4 := emitOp("aten.unsqueeze.default", testSlotMeta("bool", opt.b, opt.s, 1, tLen), []*pb.OpArg{slotArg(validSlot), intArg(2)})
		invMask := emitOp("aten.bitwise_not.default", testSlotMeta("bool", opt.b, opt.s, 1, tLen), []*pb.OpArg{slotArg(valid4)})
		scores := emitOp("aten.masked_fill.Scalar", testSlotMeta("float32", opt.b, opt.s, opt.h, tLen), []*pb.OpArg{
			slotArg(scScaled), slotArg(invMask), fltArg(math.Inf(-1)),
		})
		exported["scores"] = scores
		sinkV := emitOp("aten.view.default", testSlotMeta("float32", 1, 1, opt.h, 1), []*pb.OpArg{slotArg(in.attnSink), intSeqArg(1, 1, opt.h, 1)})
		amax := emitOp("aten.amax.default", testSlotMeta("float32", opt.b, opt.s, opt.h, 1), []*pb.OpArg{slotArg(scores), intSeqArg(-1), boolArg(true)})
		smax := emitOp("aten.maximum.default", testSlotMeta("float32", opt.b, opt.s, opt.h, 1), []*pb.OpArg{slotArg(amax), slotArg(sinkV)})
		shift := emitOp("aten.sub.Tensor", testSlotMeta("float32", opt.b, opt.s, opt.h, tLen), []*pb.OpArg{slotArg(scores), slotArg(smax)})
		p := emitOp("aten.exp.default", testSlotMeta("float32", opt.b, opt.s, opt.h, tLen), []*pb.OpArg{slotArg(shift)})
		pSum := emitOp("aten.sum.dim_IntList", testSlotMeta("float32", opt.b, opt.s, opt.h, 1), []*pb.OpArg{slotArg(p), intSeqArg(-1), boolArg(true)})
		sDiff := emitOp("aten.sub.Tensor", testSlotMeta("float32", opt.b, opt.s, opt.h, 1), []*pb.OpArg{slotArg(sinkV), slotArg(smax)})
		sExp := emitOp("aten.exp.default", testSlotMeta("float32", opt.b, opt.s, opt.h, 1), []*pb.OpArg{slotArg(sDiff)})
		denom := emitOp("aten.add.Tensor", testSlotMeta("float32", opt.b, opt.s, opt.h, 1), []*pb.OpArg{slotArg(pSum), slotArg(sExp)})
		pv := emitOp("aten.einsum.default", testSlotMeta("float32", qShape...), []*pb.OpArg{
			{Kind: &pb.OpArg_StringVal{StringVal: "bmht,bmtd->bmhd"}},
			seqArg(slotArg(p), slotArg(rowsF)),
		})
		oF := emitOp("aten.div.Tensor", testSlotMeta("float32", qShape...), []*pb.OpArg{slotArg(pv), slotArg(denom)})
		oCore = oF
		if opt.qDtype != "float32" {
			oCore = emitOp("aten._to_copy.default", testSlotMeta(opt.qDtype, qShape...), []*pb.OpArg{slotArg(oF)},
				&pb.NamedOpArg{Name: "dtype", Value: dtArg(opt.qDtype)})
		}
	}
	exported["o_core"] = oCore

	out := emitTailRope(oCore, 4, opt.qDtype, cosSrc, sinSrc, !opt.skipInverseSign)
	return out, exported
}

func makeCSA2DecodeReq(opt csa2DecodeTestOpts) (*pb.DefineFunctionRequest, csa2DecodeInputs) {
	b := newGQAGraphBuilder("csa2_decode_test")
	half := opt.ropeDim / 2
	posDtype := "int64"
	if opt.snapshotMutatedPos {
		posDtype = "int32"
	}
	in := csa2DecodeInputs{
		q:            b.input(opt.qDtype, opt.b, opt.s, opt.h, opt.d),
		k:            b.input(opt.kDtype, opt.b, opt.s, opt.d),
		kvNormWeight: b.input(opt.weightDtype, opt.d),
		cos:          b.input(opt.cosSinDtype, 1, opt.s, half),
		sin:          b.input(opt.cosSinDtype, 1, opt.s, half),
		kvCache:      b.input(opt.cacheDtype, opt.b, opt.maxCache, opt.d),
		cachePos:     b.input(posDtype, opt.s),
		attnSink:     b.input("float32", opt.h),
	}
	if opt.mismatchedQCos {
		in.extraCos = b.input(opt.cosSinDtype, 1, opt.s, half)
	}
	if opt.mismatchedValidPos {
		in.extraPos = b.input("int64", opt.s)
	}
	if opt.addAttnMask {
		in.attnMask = b.input("bool", opt.b, opt.s, opt.win)
	}
	if opt.addCompRows {
		in.compRows = b.input(opt.cacheDtype, opt.b, opt.s, 8, opt.d)
		in.compValid = b.input("bool", opt.b, opt.s, 8)
	}
	if opt.extraInterveningCopy {
		in.dummyBuf = b.input("float32", 4)
	}

	out, exported := buildCSA2DecodeBlock(b, in, opt)
	outputs := []uint32{out}
	if opt.exportSlot != "" {
		outputs = append(outputs, exported[opt.exportSlot])
	}
	if opt.extraCacheRead {
		outputs = append(outputs, exported["cache_read"])
	}
	req := b.build(outputs...)
	if opt.provID != 0 {
		req.Provenance = testProvenance()
	}
	return req, in
}

func assertCSA2DecodeOp(t *testing.T, op *pb.FunctionOp, in csa2DecodeInputs, opt csa2DecodeTestOpts) {
	t.Helper()
	if op.GetOp() != csa2DecodeAttentionWorkerOp {
		t.Fatalf("op = %q, want %q", op.GetOp(), csa2DecodeAttentionWorkerOp)
	}
	args := op.GetArgs()
	if len(args) != 11 {
		t.Fatalf("len(args) = %d, want 11", len(args))
	}
	wantSlots := []uint32{in.q, in.k, in.kvNormWeight, in.cos, in.sin, in.kvCache, in.cachePos, in.attnSink}
	for i, want := range wantSlots {
		if got := args[i].GetValueSlot(); got != want {
			t.Fatalf("arg[%d] slot = %d, want %d", i, got, want)
		}
	}
	if math.Abs(args[8].GetFloatVal()-opt.scale) > 1e-7 {
		t.Fatalf("scale = %v, want %v", args[8].GetFloatVal(), opt.scale)
	}
	if args[9].GetIntVal() != opt.win {
		t.Fatalf("window_size = %d, want %d", args[9].GetIntVal(), opt.win)
	}
	if math.Abs(args[10].GetFloatVal()-opt.eps) > 1e-12 {
		t.Fatalf("eps = %v, want %v", args[10].GetFloatVal(), opt.eps)
	}
}

func TestRewriteCSA2DecodeAttention_PositiveVariants(t *testing.T) {
	cases := []struct {
		name string
		mod  func(*csa2DecodeTestOpts)
	}{
		{
			name: "default_b1_bf16_partial_rope_einsum",
			mod:  func(o *csa2DecodeTestOpts) { o.provID = 2 },
		},
		{
			name: "decomposed_select_cat_stack",
			mod: func(o *csa2DecodeTestOpts) {
				o.useSelectUnbind = true
				o.useCatStack = true
			},
		},
		{
			name: "fused_aten_rms_norm_read_copy_out",
			mod: func(o *csa2DecodeTestOpts) {
				o.useFusedRMSNorm = true
				o.readCopyOut = true
				o.elideKVCast = true
			},
		},
		{
			name: "full_dim_rope_fp32",
			mod: func(o *csa2DecodeTestOpts) {
				o.d, o.ropeDim, o.scale = 64, 64, 1.0/math.Sqrt(64)
				o.qDtype, o.kDtype, o.cacheDtype, o.weightDtype = "float32", "float32", "float32", "float32"
			},
		},
		{
			name: "mixed_k_fp32_cos_bf16_batch2",
			mod: func(o *csa2DecodeTestOpts) {
				o.b, o.h = 2, 8
				o.kDtype = "float32"
				o.cosSinDtype = "bfloat16"
			},
		},
		{
			name: "fp16_window_1_max_head_dim_256",
			mod: func(o *csa2DecodeTestOpts) {
				o.d, o.ropeDim, o.win, o.scale = 256, 64, 1, 1.0/math.Sqrt(256)
				o.qDtype, o.kDtype, o.cacheDtype, o.weightDtype = "float16", "float16", "float16", "float16"
			},
		},
		{
			name: "already_fused_csa2_attention_mixed_cache_fp32",
			mod: func(o *csa2DecodeTestOpts) {
				o.usePreFusedCSA2 = true
				o.cacheDtype = "float32"
			},
		},
		{
			name: "window_1_elided_win_pos_arith_in_same_epoch",
			mod: func(o *csa2DecodeTestOpts) {
				o.win = 1
				o.elideWin1PosArith = true
			},
		},
		{
			name: "commuted_rope_mul_with_alias",
			mod: func(o *csa2DecodeTestOpts) {
				o.commuteRopeWithAlias = true
				o.useCatStack = true
			},
		},
		{
			name: "live_fx_tensor_scalar_overloads",
			mod: func(o *csa2DecodeTestOpts) {
				o.useTensorScalarOps = true
				o.elideKVCast = true
				o.eps = 1e-20
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opt := defaultCSA2DecodeOpts()
			tc.mod(&opt)
			req, in := makeCSA2DecodeReq(opt)
			orig := proto.CloneOf(req)

			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if !proto.Equal(req, orig) {
				t.Fatalf("input request mutated")
			}
			rules := ruleNames(summary)
			if len(rules) == 0 || rules[len(rules)-1] != csa2DecodeAttentionRuleName {
				t.Fatalf("summary rules = %v, want final rule %s", rules, csa2DecodeAttentionRuleName)
			}
			if !slices.Equal(opNamesOf(got), []string{csa2DecodeAttentionWorkerOp}) {
				t.Fatalf("ops = %v, want [%s]", opNamesOf(got), csa2DecodeAttentionWorkerOp)
			}
			assertCSA2DecodeOp(t, got.GetOps()[0], in, opt)
			if opt.provID != 0 && got.GetOps()[0].GetProvenanceId() != opt.provID {
				t.Fatalf("provenance = %d, want %d", got.GetOps()[0].GetProvenanceId(), opt.provID)
			}
			if !metaMatches(got.GetSlotMeta()[got.GetOutputSlots()[0]], []int64{opt.b, 1, opt.h, opt.d}, opt.qDtype) {
				t.Fatalf("output meta = %v, want %s[%d, 1, %d, %d]", got.GetSlotMeta()[got.GetOutputSlots()[0]], opt.qDtype, opt.b, opt.h, opt.d)
			}
			if _, ok := newSSAGraph(got); !ok {
				t.Fatalf("rewritten graph failed SSA validation")
			}
			for _, dev := range []string{"cpu", "tpu:0"} {
				if out, sum := rewriteDefineFunctionForDevice(req, dev); out != req || len(sum) != 0 {
					t.Fatalf("device %s unexpectedly rewrote: summary=%v", dev, sum)
				}
			}
		})
	}
}

func TestRewriteCSA2DecodeAttention_NarrowingAndBarrierCastsPreserved(t *testing.T) {
	t.Run("kv_norm_weight_narrowing_cast_not_peeled", func(t *testing.T) {
		opt := defaultCSA2DecodeOpts()
		opt.weightDtype = "float32"
		opt.narrowWeightCast = true
		req, in := makeCSA2DecodeReq(opt)
		got, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !slices.Equal(opNamesOf(got), []string{"aten._to_copy.default", csa2DecodeAttentionWorkerOp}) {
			t.Fatalf("ops = %v, want narrowing cast + %s", opNamesOf(got), csa2DecodeAttentionWorkerOp)
		}
		if wSlot := got.GetOps()[1].GetArgs()[2].GetValueSlot(); wSlot == in.kvNormWeight {
			t.Fatalf("narrowing cast on kv_norm_weight was unexpectedly peeled")
		}
	})

	t.Run("cos_sin_narrowing_casts_not_peeled", func(t *testing.T) {
		opt := defaultCSA2DecodeOpts()
		opt.cosSinDtype = "float32"
		opt.narrowCosSinCast = true
		req, in := makeCSA2DecodeReq(opt)
		got, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !slices.Equal(opNamesOf(got), []string{"aten._to_copy.default", "aten._to_copy.default", csa2DecodeAttentionWorkerOp}) {
			t.Fatalf("ops = %v, want two narrowing casts + %s", opNamesOf(got), csa2DecodeAttentionWorkerOp)
		}
		args := got.GetOps()[2].GetArgs()
		if args[3].GetValueSlot() == in.cos || args[4].GetValueSlot() == in.sin {
			t.Fatalf("narrowing casts on cos/sin were unexpectedly peeled")
		}
	})

	t.Run("cache_pos_snapshot_before_inplace_add_not_peeled", func(t *testing.T) {
		opt := defaultCSA2DecodeOpts()
		opt.snapshotMutatedPos = true
		req, in := makeCSA2DecodeReq(opt)
		got, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !slices.Equal(opNamesOf(got), []string{"aten._to_copy.default", "aten.add_.Scalar", csa2DecodeAttentionWorkerOp}) {
			t.Fatalf("ops = %v, want snapshot cast + add_ + %s", opNamesOf(got), csa2DecodeAttentionWorkerOp)
		}
		if posArg := got.GetOps()[2].GetArgs()[6].GetValueSlot(); posArg == in.cachePos {
			t.Fatalf("cache_pos snapshot was peeled past in-place add_ mutation")
		}
	})

	t.Run("cos_sin_2d_unsqueezed_before_index_copy_composes_with_fused_qk_rope", func(t *testing.T) {
		opt := defaultCSA2DecodeOpts()
		opt.h, opt.d, opt.ropeDim, opt.win, opt.maxCache, opt.scale = 4, 64, 32, 16, 32, 1.0/math.Sqrt(64)
		half := opt.ropeDim / 2

		b := newGQAGraphBuilder("deepseek_v41_2d_cos_sin")
		q := b.input(opt.qDtype, 1, 1, opt.h, opt.d)
		k := b.input(opt.kDtype, 1, 1, opt.d)
		w0 := b.input(opt.weightDtype, opt.d)
		w1 := b.input(opt.weightDtype, opt.d)
		cos2D := b.input(opt.cosSinDtype, 1, half)
		sin2D := b.input(opt.cosSinDtype, 1, half)
		kv0 := b.input(opt.cacheDtype, 1, opt.maxCache, opt.d)
		kv1 := b.input(opt.cacheDtype, 1, opt.maxCache, opt.d)
		cachePos := b.input("int64", 1)
		sink0 := b.input("float32", opt.h)
		sink1 := b.input("float32", opt.h)

		// Mirror DeepSeekV41Model.forward: unsqueeze 2D [1, half] cos/sin to 3D [1, 1, half] once before layer 0.
		cos3D := b.op("aten.unsqueeze.default", testSlotMeta(opt.cosSinDtype, 1, 1, half), []*pb.OpArg{slotArg(cos2D), intArg(0)})
		sin3D := b.op("aten.unsqueeze.default", testSlotMeta(opt.cosSinDtype, 1, 1, half), []*pb.OpArg{slotArg(sin2D), intArg(0)})

		q1, _ := buildCSA2DecodeBlock(b, csa2DecodeInputs{
			q: q, k: k, kvNormWeight: w0, cos: cos3D, sin: sin3D, kvCache: kv0, cachePos: cachePos, attnSink: sink0,
		}, opt)
		out, _ := buildCSA2DecodeBlock(b, csa2DecodeInputs{
			q: q1, k: k, kvNormWeight: w1, cos: cos3D, sin: sin3D, kvCache: kv1, cachePos: cachePos, attnSink: sink1,
		}, opt)
		req := b.build(out)

		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		wantRules := []string{csa2AttentionRuleName, fusedQKRopeRuleName, csa2DecodeAttentionRuleName}
		if !slices.Equal(ruleNames(summary), wantRules) {
			t.Fatalf("summary rules = %v, want %v", ruleNames(summary), wantRules)
		}
		wantOps := []string{"aten.unsqueeze.default", "aten.unsqueeze.default", csa2DecodeAttentionWorkerOp, csa2DecodeAttentionWorkerOp}
		if !slices.Equal(opNamesOf(got), wantOps) {
			t.Fatalf("ops = %v, want %v", opNamesOf(got), wantOps)
		}
		for _, opIdx := range []int{2, 3} {
			args := got.GetOps()[opIdx].GetArgs()
			if args[3].GetValueSlot() != cos3D || args[4].GetValueSlot() != sin3D {
				t.Fatalf("layer %d cos/sin slots = (%d, %d), want 3D (%d, %d)", opIdx-2, args[3].GetValueSlot(), args[4].GetValueSlot(), cos3D, sin3D)
			}
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatalf("rewritten graph failed SSA validation")
		}
	})

	t.Run("shared_cos_sin_cast_across_tp_all_reduce_barrier", func(t *testing.T) {
		opt := defaultCSA2DecodeOpts()
		opt.h, opt.d, opt.ropeDim, opt.win, opt.maxCache, opt.scale = 4, 64, 32, 16, 32, 1.0/math.Sqrt(64)
		opt.cosSinDtype = "float32"
		opt.useTensorScalarOps = true
		half := opt.ropeDim / 2

		b := newGQAGraphBuilder("deepseek_v41_tp_cross_barrier_cast")
		q := b.input(opt.qDtype, 1, 1, opt.h, opt.d)
		k := b.input(opt.kDtype, 1, 1, opt.d)
		w0 := b.input(opt.weightDtype, opt.d)
		w1 := b.input(opt.weightDtype, opt.d)
		cosBF16 := b.input("bfloat16", 1, 1, half)
		sinBF16 := b.input("bfloat16", 1, 1, half)
		kv0 := b.input(opt.cacheDtype, 1, opt.maxCache, opt.d)
		kv1 := b.input(opt.cacheDtype, 1, opt.maxCache, opt.d)
		cachePos := b.input("int64", 1)
		sink0 := b.input("float32", opt.h)
		sink1 := b.input("float32", opt.h)

		// Shared widening casts computed once before layer 0, separated from layer 1 by a TP all-reduce barrier.
		cosF32 := b.op("aten._to_copy.default", testSlotMeta("float32", 1, 1, half), []*pb.OpArg{slotArg(cosBF16)},
			&pb.NamedOpArg{Name: "dtype", Value: dtArg("float32")})
		sinF32 := b.op("aten._to_copy.default", testSlotMeta("float32", 1, 1, half), []*pb.OpArg{slotArg(sinBF16)},
			&pb.NamedOpArg{Name: "dtype", Value: dtArg("float32")})

		q1, _ := buildCSA2DecodeBlock(b, csa2DecodeInputs{
			q: q, k: k, kvNormWeight: w0, cos: cosF32, sin: sinF32, kvCache: kv0, cachePos: cachePos, attnSink: sink0,
		}, opt)
		q1Reduced := b.op(TPAllReduceSumOp, testSlotMeta(opt.qDtype, 1, 1, opt.h, opt.d), []*pb.OpArg{slotArg(q1)})
		out, _ := buildCSA2DecodeBlock(b, csa2DecodeInputs{
			q: q1Reduced, k: k, kvNormWeight: w1, cos: cosF32, sin: sinF32, kvCache: kv1, cachePos: cachePos, attnSink: sink1,
		}, opt)
		req := b.build(out)

		got, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		wantOps := []string{csa2DecodeAttentionWorkerOp, TPAllReduceSumOp, csa2DecodeAttentionWorkerOp}
		if !slices.Equal(opNamesOf(got), wantOps) {
			t.Fatalf("ops = %v, want %v", opNamesOf(got), wantOps)
		}
		for _, opIdx := range []int{0, 2} {
			args := got.GetOps()[opIdx].GetArgs()
			if args[3].GetValueSlot() != cosBF16 || args[4].GetValueSlot() != sinBF16 {
				t.Fatalf("layer %d cos/sin = (%d, %d), want peeled bf16 (%d, %d)", opIdx/2, args[3].GetValueSlot(), args[4].GetValueSlot(), cosBF16, sinBF16)
			}
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatalf("rewritten graph failed SSA validation")
		}
	})
}

func TestRewriteCSA2DecodeAttention_RopeTableFolding(t *testing.T) {
	const tableLen = int64(256)
	opt := defaultCSA2DecodeOpts()
	half := opt.ropeDim / 2
	pair := func(b *gqaGraphBuilder, op string, mt *pb.SlotMeta, a, x uint32, rest []*pb.OpArg, kw ...*pb.NamedOpArg) (uint32, uint32) {
		return b.op(op, mt, append([]*pb.OpArg{slotArg(a)}, rest...), kw...), b.op(op, mt, append([]*pb.OpArg{slotArg(x)}, rest...), kw...)
	}
	cast2 := func(b *gqaGraphBuilder, c, s uint32, dt string, sh ...int64) (uint32, uint32) {
		return pair(b, "aten._to_copy.default", testSlotMeta(dt, sh...), c, s, nil, &pb.NamedOpArg{Name: "dtype", Value: dtArg(dt)})
	}
	idxUnsq := func(b *gqaGraphBuilder, cT, sT, pos uint32, dt, castDt string) (uint32, uint32) {
		c, s := pair(b, "aten.index.Tensor", testSlotMeta(dt, 1, half), cT, sT, []*pb.OpArg{seqArg(slotArg(pos))})
		if castDt != "" {
			c, s = cast2(b, c, s, castDt, 1, half)
			dt = castDt
		}
		return pair(b, "aten.unsqueeze.default", testSlotMeta(dt, 1, 1, half), c, s, []*pb.OpArg{intArg(0)})
	}
	newLayer := func(b *gqaGraphBuilder) csa2DecodeInputs {
		return csa2DecodeInputs{
			q: b.input(opt.qDtype, opt.b, 1, opt.h, opt.d), k: b.input(opt.kDtype, opt.b, 1, opt.d),
			kvNormWeight: b.input(opt.weightDtype, opt.d), kvCache: b.input(opt.cacheDtype, opt.b, opt.maxCache, opt.d),
			attnSink: b.input("float32", opt.h),
		}
	}
	oneOp := []string{csa2DecodeAttentionWorkerOp}

	for _, tc := range []struct {
		name, tblDt, posDt string
		tblShape, posShape []int64
		wantOps            []string
		wantFold           bool
		emit               func(*gqaGraphBuilder, uint32, uint32, uint32, uint32) (uint32, uint32, uint32)
	}{
		{
			name: "aten_index_2d_with_cast", tblDt: "bfloat16", wantOps: oneOp, wantFold: true,
			emit: func(b *gqaGraphBuilder, cT, sT, pos, _ uint32) (uint32, uint32, uint32) {
				c, s := idxUnsq(b, cT, sT, pos, "bfloat16", "float32")
				return c, s, pos
			},
		},
		{
			name: "aten_index_2d_shared_pos1d_view_and_clamp", posShape: []int64{1, 1}, wantOps: []string{"aten.view.default", csa2DecodeAttentionWorkerOp}, wantFold: true,
			emit: func(b *gqaGraphBuilder, cT, sT, pos2D, _ uint32) (uint32, uint32, uint32) {
				pos1D := b.op("aten.view.default", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(pos2D), intSeqArg(1)})
				clamped := b.op("aten.clamp.default", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(pos1D), intArg(0), intArg(tableLen - 1)})
				c, s := idxUnsq(b, cT, sT, clamped, "float32", "")
				return c, s, pos1D
			},
		},
		{
			name: "aten_index_select_3d_with_clamp_and_pos_cast", tblShape: []int64{1, tableLen, half}, tblDt: "bfloat16", posDt: "int32", wantOps: oneOp, wantFold: true,
			emit: func(b *gqaGraphBuilder, cT, sT, pos, _ uint32) (uint32, uint32, uint32) {
				p64 := b.op("aten._to_copy.default", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(pos)}, &pb.NamedOpArg{Name: "dtype", Value: dtArg("int64")})
				clamped := b.op("aten.clamp.default", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(p64), intArg(0), intArg(tableLen - 1)})
				c, s := pair(b, "aten.index_select.default", testSlotMeta("bfloat16", 1, 1, half), cT, sT, []*pb.OpArg{intArg(1), slotArg(clamped)})
				c, s = cast2(b, c, s, "float32", 1, 1, half)
				return c, s, p64
			},
		},
		{
			name: "aten_select_2d_with_scalar_pos_and_cast", tblDt: "bfloat16", wantOps: oneOp, wantFold: true,
			emit: func(b *gqaGraphBuilder, cT, sT, pos, _ uint32) (uint32, uint32, uint32) {
				p0 := b.op("aten.select.int", testSlotMeta("int64"), []*pb.OpArg{slotArg(pos), intArg(0), intArg(0)})
				c, s := pair(b, "aten.select.int", testSlotMeta("bfloat16", half), cT, sT, []*pb.OpArg{intArg(0), slotArg(p0)})
				c, s = cast2(b, c, s, "float32", half)
				c, s = pair(b, "aten.view.default", testSlotMeta("float32", 1, 1, half), c, s, []*pb.OpArg{intSeqArg(1, 1, half)})
				return c, s, pos
			},
		},
		{
			name: "aten_slice_2d_with_pos_plus_1_and_cast", tblDt: "bfloat16", wantOps: oneOp, wantFold: true,
			emit: func(b *gqaGraphBuilder, cT, sT, pos, _ uint32) (uint32, uint32, uint32) {
				end := b.op("aten.add.Tensor", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(pos), intArg(1)})
				c, s := pair(b, "aten.slice.Tensor", testSlotMeta("bfloat16", 1, half), cT, sT, []*pb.OpArg{intArg(0), slotArg(pos), slotArg(end), intArg(1)})
				c, s = cast2(b, c, s, "float32", 1, half)
				c, s = pair(b, "aten.unsqueeze.default", testSlotMeta("float32", 1, 1, half), c, s, []*pb.OpArg{intArg(0)})
				return c, s, pos
			},
		},
		{
			name: "fallback_mismatched_pos",
			emit: func(b *gqaGraphBuilder, cT, sT, pos, other uint32) (uint32, uint32, uint32) {
				c, s := idxUnsq(b, cT, sT, other, "float32", "")
				return c, s, pos
			},
		},
		{
			name: "fallback_narrowing_cast",
			emit: func(b *gqaGraphBuilder, cT, sT, pos, _ uint32) (uint32, uint32, uint32) {
				c, s := idxUnsq(b, cT, sT, pos, "float32", "bfloat16")
				c, s = cast2(b, c, s, "float32", 1, 1, half)
				return c, s, pos
			},
		},
		{
			name: "fallback_wrong_slice_end",
			emit: func(b *gqaGraphBuilder, cT, sT, pos, _ uint32) (uint32, uint32, uint32) {
				end := b.op("aten.add.Scalar", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(pos), intArg(2)})
				c, s := pair(b, "aten.slice.Tensor", testSlotMeta("float32", 1, half), cT, sT, []*pb.OpArg{intArg(0), slotArg(pos), slotArg(end), intArg(1)})
				c, s = pair(b, "aten.unsqueeze.default", testSlotMeta("float32", 1, 1, half), c, s, []*pb.OpArg{intArg(0)})
				return c, s, pos
			},
		},
		{
			name: "fallback_pos_mutated_after_lookup",
			emit: func(b *gqaGraphBuilder, cT, sT, pos, _ uint32) (uint32, uint32, uint32) {
				c, s := idxUnsq(b, cT, sT, pos, "float32", "")
				_ = b.op("aten.add_.Scalar", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(pos), intArg(1)})
				return c, s, pos
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newGQAGraphBuilder("csa2_decode_rope_table")
			in := newLayer(b)
			tblDt, posDt, tblSh, posSh := "float32", "int64", []int64{tableLen, half}, []int64{1}
			if tc.tblDt != "" {
				tblDt = tc.tblDt
			}
			if tc.posDt != "" {
				posDt = tc.posDt
			}
			if tc.tblShape != nil {
				tblSh = tc.tblShape
			}
			if tc.posShape != nil {
				posSh = tc.posShape
			}
			cosTbl, sinTbl := b.input(tblDt, tblSh...), b.input(tblDt, tblSh...)
			posIn, otherPos := b.input(posDt, posSh...), b.input(posDt, posSh...)
			in.cos, in.sin, in.cachePos = tc.emit(b, cosTbl, sinTbl, posIn, otherPos)
			out, _ := buildCSA2DecodeBlock(b, in, opt)
			got, _ := rewriteDefineFunctionForDevice(b.build(out), "cuda:0")
			if !hasOp(got, csa2DecodeAttentionWorkerOp) {
				t.Fatalf("expected %s rewrite, ops=%v", csa2DecodeAttentionWorkerOp, opNamesOf(got))
			}
			attn := got.GetOps()[len(got.GetOps())-1]
			if folded := attn.GetArgs()[3].GetValueSlot() == cosTbl && attn.GetArgs()[4].GetValueSlot() == sinTbl; folded != tc.wantFold {
				t.Fatalf("folded=%v (slots %d,%d vs tables %d,%d), want %v", folded, attn.GetArgs()[3].GetValueSlot(), attn.GetArgs()[4].GetValueSlot(), cosTbl, sinTbl, tc.wantFold)
			}
			if tc.wantOps != nil && !slices.Equal(opNamesOf(got), tc.wantOps) {
				t.Fatalf("ops = %v, want %v", opNamesOf(got), tc.wantOps)
			}
			if _, ok := newSSAGraph(got); !ok {
				t.Fatalf("rewritten graph failed SSA validation")
			}
		})
	}

	t.Run("multi_layer_shared_table_lookup_across_tp_barrier", func(t *testing.T) {
		b := newGQAGraphBuilder("csa2_decode_two_layer_rope_table")
		cosTbl, sinTbl, pos := b.input("bfloat16", tableLen, half), b.input("bfloat16", tableLen, half), b.input("int64", 1)
		l0, l1 := newLayer(b), newLayer(b)
		l0.cos, l0.sin = idxUnsq(b, cosTbl, sinTbl, pos, "bfloat16", "float32")
		l1.cos, l1.sin, l0.cachePos, l1.cachePos = l0.cos, l0.sin, pos, pos
		o0, _ := buildCSA2DecodeBlock(b, l0, opt)
		l1.q = b.op(TPAllReduceSumOp, testSlotMeta(opt.qDtype, opt.b, 1, opt.h, opt.d), []*pb.OpArg{slotArg(o0)})
		o1, _ := buildCSA2DecodeBlock(b, l1, opt)
		got, _ := rewriteDefineFunctionForDevice(b.build(o1), "cuda:0")
		if want := []string{csa2DecodeAttentionWorkerOp, TPAllReduceSumOp, csa2DecodeAttentionWorkerOp}; !slices.Equal(opNamesOf(got), want) {
			t.Fatalf("ops = %v, want %v", opNamesOf(got), want)
		}
		for _, idx := range []int{0, 2} {
			if a := got.GetOps()[idx].GetArgs(); a[3].GetValueSlot() != cosTbl || a[4].GetValueSlot() != sinTbl {
				t.Fatalf("op[%d] cos/sin = (%d,%d), want (%d,%d)", idx, a[3].GetValueSlot(), a[4].GetValueSlot(), cosTbl, sinTbl)
			}
		}
	})

	t.Run("deepseek_v41_while_loop_shared_index_select_across_premix_and_engram", func(t *testing.T) {
		b := newGQAGraphBuilder("deepseek_v41_while_loop_rope_table")
		cosTbl, sinTbl := b.input("float32", tableLen, half), b.input("float32", tableLen, half)
		step := b.input("int64")
		l0, l1 := newLayer(b), newLayer(b)

		pos := b.op("aten.add.Scalar", testSlotMeta("int64"), []*pb.OpArg{slotArg(step), intArg(3)})
		cachePos := b.op("aten.unsqueeze.default", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(pos), intArg(0)})
		c2d, s2d := pair(b, "aten.index_select.default", testSlotMeta("float32", 1, half), cosTbl, sinTbl, []*pb.OpArg{intArg(0), slotArg(cachePos)})
		c3d, s3d := pair(b, "aten.unsqueeze.default", testSlotMeta("float32", 1, 1, half), c2d, s2d, []*pb.OpArg{intArg(0)})

		// Mirror DeepSeekV41Model.forward pre_mix[:, :, 0] = 1.0 (live aten.fill_.Tensor and functionalized scatter).
		preMix := b.op("aten.new_zeros.default", testSlotMeta("float32", 1, 1, 2), []*pb.OpArg{slotArg(l0.q), intSeqArg(1, 1, 2)})
		pm0 := b.op("aten.select.int", testSlotMeta("float32", 1, 1), []*pb.OpArg{slotArg(preMix), intArg(2), intArg(0)})
		oneScalar := b.op("aten.scalar_tensor.default", testSlotMeta("float32"), []*pb.OpArg{fltArg(1.0)})
		_ = b.op("aten.fill_.Tensor", testSlotMeta("float32", 1, 1), []*pb.OpArg{slotArg(pm0), slotArg(oneScalar)})
		pmFilled := b.op("aten.fill.Scalar", testSlotMeta("float32", 1, 1), []*pb.OpArg{slotArg(pm0), fltArg(1.0)})
		pmScat := b.op("aten.select_scatter.default", testSlotMeta("float32", 1, 1, 2), []*pb.OpArg{slotArg(preMix), slotArg(pmFilled), intArg(2), intArg(0)})
		_ = b.op("aten.slice_scatter.default", testSlotMeta("float32", 1, 1, 2), []*pb.OpArg{slotArg(preMix), slotArg(pmScat), intArg(0), intArg(0), intArg(1), intArg(1)})

		l0.cos, l0.sin, l0.cachePos = c3d, s3d, cachePos
		l1.cos, l1.sin, l1.cachePos = c3d, s3d, cachePos
		o0, _ := buildCSA2DecodeBlock(b, l0, opt)
		o0AR := b.op(TPAllReduceSumOp, testSlotMeta(opt.qDtype, opt.b, 1, opt.h, opt.d), []*pb.OpArg{slotArg(o0)})
		// Mirror DeepSeekV41Engram pure ops between layers.
		sq := b.op("aten.square.default", testSlotMeta(opt.qDtype, opt.b, 1, opt.h, opt.d), []*pb.OpArg{slotArg(o0AR)})
		l1.q = b.op("aten.copysign.Tensor", testSlotMeta(opt.qDtype, opt.b, 1, opt.h, opt.d), []*pb.OpArg{slotArg(sq), slotArg(o0AR)})
		o1, _ := buildCSA2DecodeBlock(b, l1, opt)

		got, _ := rewriteDefineFunctionForDevice(b.build(o1), "cuda:0")
		var csa2Ops []*pb.FunctionOp
		for _, op := range got.GetOps() {
			switch op.GetOp() {
			case csa2DecodeAttentionWorkerOp:
				csa2Ops = append(csa2Ops, op)
			case "aten.index_select.default":
				t.Fatalf("unexpected remaining RoPE %s in ops=%v", op.GetOp(), opNamesOf(got))
			}
		}
		if len(csa2Ops) != 2 {
			t.Fatalf("got %d %s ops, want 2 (ops=%v)", len(csa2Ops), csa2DecodeAttentionWorkerOp, opNamesOf(got))
		}
		for i, op := range csa2Ops {
			if a := op.GetArgs(); a[3].GetValueSlot() != cosTbl || a[4].GetValueSlot() != sinTbl {
				t.Fatalf("layer %d cos/sin = (%d,%d), want tables (%d,%d)", i, a[3].GetValueSlot(), a[4].GetValueSlot(), cosTbl, sinTbl)
			}
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatalf("rewritten graph failed SSA validation")
		}
	})
}

func TestRewriteCSA2DecodeAttention_WhileLoopPrefillFallbackAndMultiLayer(t *testing.T) {
	t.Run("while_loop_decode_rewrites_while_prefill_falls_back_to_csa2_attention", func(t *testing.T) {
		prefillOpt := defaultCSA2DecodeOpts()
		prefillOpt.s = 4
		prefillReq, _ := makeCSA2DecodeReq(prefillOpt)

		decodeOpt := defaultCSA2DecodeOpts()
		decodeReq, decodeIn := makeCSA2DecodeReq(decodeOpt)

		nIn := decodeReq.GetNumInputs()
		cond := &pb.FunctionSubgraph{
			NumInputs:   nIn,
			OutputSlots: []uint32{nIn},
			SlotMeta:    append(slices.Clone(decodeReq.GetSlotMeta()[:nIn]), testSlotMeta("bool")),
			Ops:         []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(decodeIn.cachePos), intArg(8)}}},
		}
		body := &pb.FunctionSubgraph{
			NumInputs:   nIn,
			Ops:         decodeReq.GetOps(),
			OutputSlots: decodeReq.GetOutputSlots(),
			SlotMeta:    decodeReq.GetSlotMeta(),
		}
		loopReq := &pb.DefineFunctionRequest{
			Name:        "deepseek_v41_decode_loop",
			NumInputs:   nIn,
			SlotMeta:    append(slices.Clone(decodeReq.GetSlotMeta()[:nIn]), testSlotMeta(decodeOpt.qDtype, decodeOpt.b, 1, decodeOpt.h, decodeOpt.d)),
			OutputSlots: []uint32{nIn},
			Ops: []*pb.FunctionOp{{
				WhileLoop: &pb.WhileLoopOp{
					CarriedSlots:   []uint32{0},
					InvariantSlots: []uint32{1, 2, 3, 4, 5, 6, 7},
					Cond:           cond,
					Body:           body,
				},
			}},
		}

		preGot, preSum := rewriteDefineFunctionForDevice(prefillReq, "cuda:0")
		if hasOp(preGot, csa2DecodeAttentionWorkerOp) || !hasOp(preGot, csa2AttentionWorkerOp) {
			t.Fatalf("prefill (S=4) ops = %v summary = %v, want fallback to %s", opNamesOf(preGot), preSum, csa2AttentionWorkerOp)
		}

		loopGot, loopSum := rewriteDefineFunctionForDevice(loopReq, "cuda:0")
		if !slices.Equal(ruleNames(loopSum), []string{csa2AttentionRuleName, fusedQKRopeRuleName, csa2DecodeAttentionRuleName}) {
			t.Fatalf("while_loop summary = %v, want [%s %s %s]", ruleNames(loopSum), csa2AttentionRuleName, fusedQKRopeRuleName, csa2DecodeAttentionRuleName)
		}
		gotBody := loopGot.GetOps()[0].GetWhileLoop().GetBody()
		if len(gotBody.GetOps()) != 1 || gotBody.GetOps()[0].GetOp() != csa2DecodeAttentionWorkerOp {
			t.Fatalf("while_loop body ops = %v, want single %s", gotBody.GetOps(), csa2DecodeAttentionWorkerOp)
		}
		assertCSA2DecodeOp(t, gotBody.GetOps()[0], decodeIn, decodeOpt)
	})

	t.Run("multi_layer_exceeding_max_passes_and_mixed_compressed_layers", func(t *testing.T) {
		const numWindowLayers = 12 // Exceeds maxRewritePasses (8) for both pure and replacedImpure passes.
		opt := defaultCSA2DecodeOpts()
		opt.h, opt.d, opt.ropeDim, opt.win, opt.maxCache, opt.scale = 4, 64, 32, 16, 32, 1.0/math.Sqrt(64)

		b := newGQAGraphBuilder("multi_layer_decode")
		cos := b.input(opt.cosSinDtype, 1, 1, opt.ropeDim/2)
		sin := b.input(opt.cosSinDtype, 1, 1, opt.ropeDim/2)
		cachePos := b.input("int64", 1)
		q := b.input(opt.qDtype, 1, 1, opt.h, opt.d)
		k := b.input(opt.kDtype, 1, 1, opt.d)
		compRows := b.input(opt.cacheDtype, 1, 1, 8, opt.d)
		compValid := b.input("bool", 1, 1, 8)
		totalLayers := numWindowLayers + 1
		weights, caches, sinks := make([]uint32, totalLayers), make([]uint32, totalLayers), make([]uint32, totalLayers)
		for layer := range totalLayers {
			weights[layer] = b.input(opt.weightDtype, opt.d)
			caches[layer] = b.input(opt.cacheDtype, 1, opt.maxCache, opt.d)
			sinks[layer] = b.input("float32", opt.h)
		}

		curQ := q
		for layer := range totalLayers {
			layerOpt := opt
			if layer == numWindowLayers {
				layerOpt.addCompRows = true
			}
			curQ, _ = buildCSA2DecodeBlock(b, csa2DecodeInputs{
				q: curQ, k: k, kvNormWeight: weights[layer], cos: cos, sin: sin, kvCache: caches[layer], cachePos: cachePos, attnSink: sinks[layer],
				compRows: compRows, compValid: compValid,
			}, layerOpt)
		}
		req := b.build(curQ)

		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		decodeCount, csa2Count := 0, 0
		for _, op := range got.GetOps() {
			switch op.GetOp() {
			case csa2DecodeAttentionWorkerOp:
				decodeCount++
			case csa2AttentionWorkerOp:
				csa2Count++
			}
		}
		if decodeCount != numWindowLayers || csa2Count != 1 {
			t.Fatalf("got decode=%d csa2=%d (summary=%v), want decode=%d csa2=1", decodeCount, csa2Count, summary, numWindowLayers)
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatalf("multi-layer rewritten graph failed SSA validation")
		}
	})
}

func TestRewriteCSA2DecodeAttention_OptimizationRecipeReplay(t *testing.T) {
	opt := defaultCSA2DecodeOpts()
	req, in := makeCSA2DecodeReq(opt)

	wantRewritten, defaultSummary := rewriteDefineFunctionForDevice(req, "cuda:0")
	recipe := RecordOptimizationRecipe(req, "cuda:0", defaultSummary)
	wantSteps := []string{csa2AttentionRuleName, fusedQKRopeRuleName, csa2DecodeAttentionRuleName}
	if !slices.Equal(ruleNames(defaultSummary), wantSteps) || len(recipe.Steps) != len(wantSteps) {
		t.Fatalf("recorded recipe steps = %+v, want %v", recipe.Steps, wantSteps)
	}

	replayed, summary, err := ApplyOptimizationRecipe(req, "cuda:0", recipe)
	if err != nil {
		t.Fatalf("ApplyOptimizationRecipe: %v", err)
	}
	if !slices.Equal(ruleNames(summary), wantSteps) || !proto.Equal(replayed, wantRewritten) {
		t.Fatalf("replayed mismatch: summary=%v ops=%v", ruleNames(summary), opNamesOf(replayed))
	}
	assertCSA2DecodeOp(t, replayed.GetOps()[0], in, opt)

	// Replaying csa2_attention + csa2_decode_attention without fused_qk_rope also succeeds.
	noFusedRopeRecipe := OptimizationRecipe{
		GraphFingerprint: recipe.GraphFingerprint,
		Device:           "cuda",
		Steps: []OptimizationStep{
			{Rule: csa2AttentionRuleName, Enabled: true},
			{Rule: csa2DecodeAttentionRuleName, Enabled: true},
		},
	}
	noFR, noFRSum, err := ApplyOptimizationRecipe(req, "cuda:0", noFusedRopeRecipe)
	if err != nil {
		t.Fatalf("no-fused-rope ApplyOptimizationRecipe: %v", err)
	}
	if !slices.Equal(ruleNames(noFRSum), []string{csa2AttentionRuleName, csa2DecodeAttentionRuleName}) ||
		!slices.Equal(opNamesOf(noFR), []string{csa2DecodeAttentionWorkerOp}) {
		t.Fatalf("no-fused-rope replay got summary=%v ops=%v", ruleNames(noFRSum), opNamesOf(noFR))
	}

	// Disabling csa2_decode_attention cleanly falls back to csa2_attention.
	fallbackRecipe := OptimizationRecipe{
		GraphFingerprint: recipe.GraphFingerprint,
		Device:           "cuda",
		Steps: []OptimizationStep{
			{Rule: csa2AttentionRuleName, Enabled: true},
			{Rule: csa2DecodeAttentionRuleName, Enabled: false},
		},
	}
	fallback, fbSum, err := ApplyOptimizationRecipe(req, "cuda:0", fallbackRecipe)
	if err != nil {
		t.Fatalf("fallback ApplyOptimizationRecipe: %v", err)
	}
	if !slices.Equal(ruleNames(fbSum), []string{csa2AttentionRuleName}) || hasOp(fallback, csa2DecodeAttentionWorkerOp) || !hasOp(fallback, csa2AttentionWorkerOp) {
		t.Fatalf("fallback replay got summary=%v ops=%v", ruleNames(fbSum), opNamesOf(fallback))
	}
}

func TestRewriteCSA2DecodeAttention_FailClosedCases(t *testing.T) {
	type failCase struct {
		name               string
		mod                func(*csa2DecodeTestOpts)
		wantFallbackToCSA2 bool
	}
	cases := []failCase{
		{"prefill_seq_gt_1", func(o *csa2DecodeTestOpts) { o.s = 4 }, true},
		{"compressed_layer_cat_rows", func(o *csa2DecodeTestOpts) { o.addCompRows = true }, true},
		{"attention_mask_present", func(o *csa2DecodeTestOpts) { o.addAttnMask = true }, true},
		{"head_dim_exceeds_256", func(o *csa2DecodeTestOpts) { o.d = 512; o.scale = 1.0 / math.Sqrt(512) }, false},
		{"per_batch_weight_view_b_eq_d", func(o *csa2DecodeTestOpts) { o.b = 64; o.d = 64; o.ropeDim = 32; o.perBatchWeightView = true }, true},
		{"wrong_k_rmsnorm_pow_exponent", func(o *csa2DecodeTestOpts) { o.wrongKNormPow = true }, true},
		{"negative_k_rmsnorm_eps", func(o *csa2DecodeTestOpts) { o.negativeEps = true }, true},
		{"k_aliases_kv_cache", func(o *csa2DecodeTestOpts) { o.aliasKFromCache = true }, true},
		{"missing_inverse_rope_sign", func(o *csa2DecodeTestOpts) { o.skipInverseSign = true }, true},
		{"mismatched_q_cos", func(o *csa2DecodeTestOpts) { o.mismatchedQCos = true }, true},
		{"mismatched_valid_cache_pos", func(o *csa2DecodeTestOpts) { o.mismatchedValidPos = true }, true},
		{"wrong_clamp_max", func(o *csa2DecodeTestOpts) { o.wrongClampMax = true }, true},
		{"wrong_window_offset", func(o *csa2DecodeTestOpts) { o.wrongWinOffset = true }, true},
		{"intervening_impure_barrier", func(o *csa2DecodeTestOpts) { o.extraInterveningCopy = true }, true},
		{"intervening_kv_cache_read", func(o *csa2DecodeTestOpts) { o.extraCacheRead = true }, true},
	}
	for _, exportName := range []string{"q_rope", "k_norm", "kv_cur", "copy_out", "win_pos", "win_valid", "win_rows", "scores", "o_core"} {
		name := exportName
		cases = append(cases, failCase{
			name: fmt.Sprintf("external_use_%s", name),
			mod:  func(o *csa2DecodeTestOpts) { o.exportSlot = name },
		})
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opt := defaultCSA2DecodeOpts()
			tc.mod(&opt)
			req, _ := makeCSA2DecodeReq(opt)

			got, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
			if hasOp(got, csa2DecodeAttentionWorkerOp) {
				t.Fatalf("unexpectedly emitted %s for %s", csa2DecodeAttentionWorkerOp, tc.name)
			}
			if tc.wantFallbackToCSA2 && !hasOp(got, csa2AttentionWorkerOp) {
				t.Fatalf("expected fallback to %s for %s, ops=%v", csa2AttentionWorkerOp, tc.name, opNamesOf(got))
			}
		})
	}

	t.Run("zero_centered_k_rmsnorm_preserves_shifted_weight", func(t *testing.T) {
		opt := defaultCSA2DecodeOpts()
		opt.zeroCenteredKNorm = true
		req, in := makeCSA2DecodeReq(opt)
		got, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !slices.Equal(opNamesOf(got), []string{"aten._to_copy.default", "aten.add.Scalar", csa2DecodeAttentionWorkerOp}) {
			t.Fatalf("ops = %v, want cast + add.Scalar(1.0) + %s", opNamesOf(got), csa2DecodeAttentionWorkerOp)
		}
		if wArg := got.GetOps()[2].GetArgs()[2].GetValueSlot(); wArg == in.kvNormWeight {
			t.Fatalf("kv_norm_weight arg unexpectedly bypassed add.Scalar(1.0)")
		}
	})
}

type csa2DecodeParityProxy struct {
	*Server
	rules   []ssaRewriteRule
	applied atomic.Uint32
}

func (p *csa2DecodeParityProxy) DefineFunction(ctx context.Context, req *pb.DefineFunctionRequest) (*pb.DefineFunctionResponse, error) {
	rewritten, summary := rewriteDefineFunctionWithRuleSummary(req, p.rules)
	for _, info := range summary {
		if info.GetRule() == csa2DecodeAttentionRuleName {
			p.applied.Add(info.GetAppliedCount())
		}
	}
	return p.Server.DefineFunction(ctx, rewritten)
}

func countRewriteRule(summary []*pb.FunctionRewriteRuleInfo, name string) uint32 {
	for _, info := range summary {
		if info.GetRule() == name {
			return info.GetAppliedCount()
		}
	}
	return 0
}

func countWhileLoopBodyOp(req *pb.DefineFunctionRequest, opName string) int {
	count := 0
	for _, op := range req.GetOps() {
		wl := op.GetWhileLoop()
		if wl == nil {
			continue
		}
		for _, bop := range wl.GetBody().GetOps() {
			if bop.GetOp() == opName {
				count++
			}
		}
	}
	return count
}

func TestRewriteCSA2DecodeAttention_RealDeepSeekV41WhileLoop(t *testing.T) {
	const checkImport = "import torch_vxpu, vxpu.remote_compile, vxpu.models.deepseek_v41, vxpu.models.generate"
	traceDir := t.TempDir()
	var plainSrv *Server
	pyBin, pyPath, plainAddr := startRouterWithRealWorkerOptions(t, checkImport, "", traceDir, func(s *Server) {
		plainSrv = s
	})

	// Expose a proxy endpoint backed by the same worker that forces the CSA2 decode
	// rewrite chain so the real Python CPU worker executes vxpu.csa2_decode_attention.default
	// via its registered reference kernel inside the WhileLoop.
	var csa2Rules []ssaRewriteRule
	for _, r := range activeRewriteRulesForDevice("cuda:0", defaultRewriteRules) {
		if r.name == csa2AttentionRuleName || r.name == fusedQKRopeRuleName || r.name == csa2DecodeAttentionRuleName {
			csa2Rules = append(csa2Rules, r)
		}
	}
	parityProxy := &csa2DecodeParityProxy{Server: plainSrv, rules: csa2Rules}
	fusedAddr := startTestGRPC(t, func(s *grpc.Server) {
		pb.RegisterTensorWorkerServer(s, parityProxy)
	}, grpc.MaxRecvMsgSize(workerMaxMsgSize), grpc.MaxSendMsgSize(workerMaxMsgSize))

	const script = `
import os, sys, torch, torch_vxpu
from vxpu import remote_compile
from vxpu.models import deepseek_v41, generate

plain_addr, fused_addr = sys.argv[1], sys.argv[2]
req_device = os.environ.get("VXPU_TEST_DEVICE", "cpu") or "cpu"
torch.manual_seed(11)

cfg = deepseek_v41.DeepSeekV41Config(
    vocab_size=64,
    hidden_size=32,
    moe_intermediate_size=16,
    num_hidden_layers=2,
    num_attention_heads=8,
    num_key_value_heads=1,
    head_dim=32,
    qk_rope_head_dim=8,
    q_lora_rank=16,
    o_lora_rank=16,
    o_groups=4,
    sliding_window=4,
    compress_ratios=(0, 0),
    kv_source_layer_ids=(),
    index_source_layer_ids=(),
    engram_layer_ids=(),
    n_routed_experts=4,
    n_shared_experts=1,
    num_experts_per_tok=2,
    hc_mult=2,
    hc_sinkhorn_iters=4,
    fp8_block_size=(16, 16),
    dtype=torch.bfloat16,
)
base = deepseek_v41.DeepSeekV41ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
state = {k: v.detach().clone() for k, v in base.state_dict().items()}
prompt = torch.tensor([[3, 7, 11, 15]], dtype=torch.long)

with torch.no_grad():
    eager_cache = base.allocate_cache(1, 16)
    eager_dec = generate.WhileLoopDecoder(base, eager_cache, max_new_tokens=4, eos_token_ids=())
    eager_tokens = eager_dec(prompt, None, None)
    eager_kv = [c.detach().clone() for c in eager_cache.window_kv_cache]

def run_remote(addr):
    torch.compiler.reset()
    with torch_vxpu.connect(addr, device=req_device):
        model = deepseek_v41.DeepSeekV41ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
        model.load_state_dict(state)
        rem = model.to("vxpu")
        cache = rem.allocate_cache(1, 16)
        dec = generate.WhileLoopDecoder(rem, cache, max_new_tokens=4, eos_token_ids=())
        comp = torch.compile(dec, backend=remote_compile.make_backend(compile=False), fullgraph=True, dynamic=False)
        with torch.no_grad():
            tokens = comp(prompt.to("vxpu"), None, None).cpu()
            kv = [c.cpu() for c in cache.window_kv_cache]
        del comp, dec, cache, rem, model
        return tokens, kv

plain_tokens, plain_kv = run_remote(plain_addr)
fused_tokens, fused_kv = run_remote(fused_addr)
assert torch.equal(plain_tokens, eager_tokens), f"plain tokens {plain_tokens} != eager {eager_tokens}"
assert torch.equal(fused_tokens, eager_tokens), f"fused tokens {fused_tokens} != eager {eager_tokens}"
for idx, (ek, pk, fk) in enumerate(zip(eager_kv, plain_kv, fused_kv)):
    assert torch.allclose(pk, ek, atol=1e-2, rtol=1e-2), f"layer {idx} plain kv diff={(pk - ek).abs().max().item()}"
    assert torch.allclose(fk, ek, atol=1e-2, rtol=1e-2), f"layer {idx} fused kv diff={(fk - ek).abs().max().item()}"
print(f"OK tokens={fused_tokens.tolist()}")
`

	cmd := exec.CommandContext(t.Context(), pyBin, "-c", script, plainAddr, fusedAddr)
	cmd.Env = append(os.Environ(), "PYTHONPATH="+pyPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("DeepSeekV41 WhileLoop parity script failed: %v\nOutput:\n%s", err, string(out))
	}
	t.Logf("parity output: %s", strings.TrimSpace(string(out)))

	const wantLayers = 2
	if got := parityProxy.applied.Load(); got != wantLayers {
		t.Fatalf("parity proxy applied %s %d times, want %d", csa2DecodeAttentionRuleName, got, wantLayers)
	}

	// Load the real live-traced pre-rewrite DefineFunctionRequest from traceDir
	// and verify both single-GPU and TP=4 CUDA rewrite pipelines fire cleanly.
	matches, err := filepath.Glob(filepath.Join(traceDir, "*.json"))
	if err != nil || len(matches) == 0 {
		t.Fatalf("expected trace artifacts in %s, got %v (err=%v)", traceDir, matches, err)
	}
	var liveReq *pb.DefineFunctionRequest
	for _, path := range matches {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read trace %s: %v", path, err)
		}
		var art pb.FunctionTraceArtifact
		if err := protojson.Unmarshal(raw, &art); err != nil {
			t.Fatalf("unmarshal trace %s: %v", path, err)
		}
		before := art.GetPreRewrite()
		if before == nil || !slices.ContainsFunc(before.GetOps(), func(op *pb.FunctionOp) bool { return op.GetWhileLoop() != nil }) {
			continue
		}
		// Prefer the plain (un-rewritten) capture that has no vxpu.csa2_decode_attention.default yet.
		if countWhileLoopBodyOp(before, csa2DecodeAttentionWorkerOp) == 0 {
			liveReq = before
			break
		}
	}
	if liveReq == nil {
		t.Fatalf("no pre-rewrite WhileLoop DefineFunctionRequest found in %s", traceDir)
	}

	assertFusedWhileLoop := func(label string, req *pb.DefineFunctionRequest, sum []*pb.FunctionRewriteRuleInfo) {
		t.Helper()
		if got := countRewriteRule(sum, csa2DecodeAttentionRuleName); got != wantLayers {
			t.Fatalf("%s: %s count = %d, want %d (summary=%v)", label, csa2DecodeAttentionRuleName, got, wantLayers, sum)
		}
		if got := countWhileLoopBodyOp(req, csa2DecodeAttentionWorkerOp); got != wantLayers {
			t.Fatalf("%s: WhileLoop body %s count = %d, want %d", label, csa2DecodeAttentionWorkerOp, got, wantLayers)
		}
		if got := countWhileLoopBodyOp(req, csa2AttentionWorkerOp); got != 0 {
			t.Fatalf("%s: WhileLoop body still has %d unfused %s ops", label, got, csa2AttentionWorkerOp)
		}
		if got := countWhileLoopBodyOp(req, fusedQKRopeWorkerOp); got != 0 {
			t.Fatalf("%s: WhileLoop body still has %d unfused %s ops", label, got, fusedQKRopeWorkerOp)
		}
		for _, opName := range []string{"aten.cos.default", "aten.sin.default", "aten.index_select.default"} {
			if got := countWhileLoopBodyOp(req, opName); got != 0 {
				t.Fatalf("%s: WhileLoop body still has %d pre-attention RoPE %s ops", label, got, opName)
			}
		}
		wantTableShape := []int64{16, 4}
		for _, op := range req.GetOps() {
			wl := op.GetWhileLoop()
			if wl == nil {
				continue
			}
			bodyMeta := wl.GetBody().GetSlotMeta()
			for _, bop := range wl.GetBody().GetOps() {
				if bop.GetOp() != csa2DecodeAttentionWorkerOp {
					continue
				}
				cosSlot, sinSlot := bop.GetArgs()[3].GetValueSlot(), bop.GetArgs()[4].GetValueSlot()
				if !slices.Equal(bodyMeta[cosSlot].GetShape(), wantTableShape) || !slices.Equal(bodyMeta[sinSlot].GetShape(), wantTableShape) {
					t.Fatalf("%s: %s cos/sin shapes = (%v, %v), want (%v, %v)", label, csa2DecodeAttentionWorkerOp,
						bodyMeta[cosSlot].GetShape(), bodyMeta[sinSlot].GetShape(), wantTableShape, wantTableShape)
				}
			}
		}
	}

	assertFixedWhileLoop := func(label string, req *pb.DefineFunctionRequest, sum []*pb.FunctionRewriteRuleInfo) {
		t.Helper()
		if got := countRewriteRule(sum, whileLoopFixedSubgraphsRuleName); got != 1 {
			t.Fatalf("%s: %s count = %d, want 1 (summary=%v)", label, whileLoopFixedSubgraphsRuleName, got, sum)
		}
		var wl *pb.WhileLoopOp
		for _, op := range req.GetOps() {
			if w := op.GetWhileLoop(); w != nil {
				wl = w
				break
			}
		}
		if wl == nil || wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS || wl.GetFixedIterations() != 3 {
			t.Fatalf("%s: while_loop lowering=%v fixed_iterations=%d, want SUBGRAPHS 3", label, wl.GetLowering(), wl.GetFixedIterations())
		}
	}

	// 1. Single-GPU CUDA default pipeline (with fused_qk_rope registered).
	singleGot, singleSum := rewriteDefineFunctionForDevice(liveReq, "cuda:0")
	assertFusedWhileLoop("single-GPU(cuda:0)", singleGot, singleSum)
	assertFixedWhileLoop("single-GPU(cuda:0)", singleGot, singleSum)

	// 2. Single-GPU CUDA pipeline without fused_qk_rope.
	var noRopeRules []ssaRewriteRule
	for _, r := range activeRewriteRulesForDevice("cuda:0", defaultRewriteRules) {
		if r.name != fusedQKRopeRuleName {
			noRopeRules = append(noRopeRules, r)
		}
	}
	noRopeGot, noRopeSum := rewriteDefineFunctionWithRuleSummary(liveReq, noRopeRules)
	assertFusedWhileLoop("single-GPU(cuda:0, no fused_qk_rope)", noRopeGot, noRopeSum)

	// 3. TP=4 sharded CUDA pipeline (pre-TP fusion -> ShardDefineFunctionTP(4) -> per-rank CUDA rewrites).
	preReq := liveReq
	if preRules := preTPFusionRules("cuda:0"); len(preRules) > 0 {
		preReq, _ = rewriteDefineFunctionWithRuleSummary(liveReq, preRules)
	}
	tpPlan, err := ShardDefineFunctionTP(preReq, 4)
	if err != nil {
		t.Fatalf("ShardDefineFunctionTP(4): %v", err)
	}
	if tpPlan.ShardedBlocks == 0 {
		t.Fatalf("ShardDefineFunctionTP(4) sharded 0 blocks on DeepSeekV41 WhileLoop graph")
	}
	for rank, rankReq := range tpPlan.RankRequests {
		rankGot, rankSum := rewriteDefineFunctionForDevice(rankReq, "cuda:0")
		assertFusedWhileLoop(fmt.Sprintf("TP=4 rank %d", rank), rankGot, rankSum)
		assertFixedWhileLoop(fmt.Sprintf("TP=4 rank %d", rank), rankGot, rankSum)
	}
}
