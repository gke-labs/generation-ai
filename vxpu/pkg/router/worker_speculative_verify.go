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

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type symDimKind uint8

const (
	symConst symDimKind = iota
	symM
	symBM
)

type symDim struct {
	kind symDimKind
	val  int64
}

type symShape []symDim

func constSymShape(shape []int64) symShape {
	out := make(symShape, len(shape))
	for i, d := range shape {
		out[i] = symDim{kind: symConst, val: d}
	}
	return out
}

func (s symShape) concrete(batchSize, width int64) []int64 {
	out := make([]int64, len(s))
	for i, d := range s {
		switch d.kind {
		case symM:
			out[i] = width
		case symBM:
			if d.val > 0 {
				out[i] = d.val * width
			} else {
				out[i] = batchSize * width
			}
		default:
			out[i] = d.val
		}
	}
	return out
}

func (s symShape) hasDynamic() bool {
	for _, d := range s {
		if d.kind != symConst {
			return true
		}
	}
	return false
}

var (
	constFactoryVerifyOps = map[string]bool{
		"aten.arange.default":        true,
		"aten.arange.start":          true,
		"aten.arange.start_step":     true,
		"aten.empty.memory_format":   true,
		"aten.full.default":          true,
		"aten.ones.default":          true,
		"aten.scalar_tensor.default": true,
		"aten.zeros.default":         true,
	}
	unaryVerifyOps = map[string]bool{
		"aten._to_copy.default":    true,
		"aten.abs.default":         true,
		"aten.add.Scalar":          true,
		"aten.alias.default":       true,
		"aten.bitwise_not.default": true,
		"aten.clamp.default":       true,
		"aten.clamp_max.default":   true,
		"aten.clamp_min.default":   true,
		"aten.clone.default":       true,
		"aten.contiguous.default":  true,
		"aten.cos.default":         true,
		"aten.div.Scalar":          true,
		"aten.empty_like.default":  true,
		"aten.eq.Scalar":           true,
		"aten.exp.default":         true,
		"aten.full_like.default":   true,
		"aten.ge.Scalar":           true,
		"aten.gelu.default":        true,
		"aten.gt.Scalar":           true,
		"aten.le.Scalar":           true,
		"aten.log.default":         true,
		"aten.logical_not.default": true,
		"aten.lt.Scalar":           true,
		"aten.mul.Scalar":          true,
		"aten.ne.Scalar":           true,
		"aten.neg.default":         true,
		"aten.ones_like.default":   true,
		"aten.pow.Tensor_Scalar":   true,
		"aten.reciprocal.default":  true,
		"aten.relu.default":        true,
		"aten.rsqrt.default":       true,
		"aten.sigmoid.default":     true,
		"aten.silu.default":        true,
		"aten.sin.default":         true,
		"aten.sqrt.default":        true,
		"aten.sub.Scalar":          true,
		"aten.tanh.default":        true,
		"aten.to.dtype":            true,
		"aten.zeros_like.default":  true,
	}
	binaryVerifyOps = map[string]bool{
		"aten.add.Tensor":           true,
		"aten.bitwise_and.Tensor":   true,
		"aten.bitwise_or.Tensor":    true,
		"aten.div.Tensor":           true,
		"aten.eq.Tensor":            true,
		"aten.ge.Tensor":            true,
		"aten.gt.Tensor":            true,
		"aten.le.Tensor":            true,
		"aten.logical_and.default":  true,
		"aten.logical_or.default":   true,
		"aten.lt.Tensor":            true,
		"aten.maximum.default":      true,
		"aten.minimum.default":      true,
		"aten.mul.Tensor":           true,
		"aten.ne.Tensor":            true,
		"aten.sub.Tensor":           true,
		"vxpu.fused_swiglu.default": true,
	}
)

func synthesizeVerifyBody(
	idx *bodySlotIndex,
	fwdOps map[int]bool,
	inputIdsSlot, pos1dSlot uint32,
	logitsInfo verifyLogitsInfo,
	verifyCarriedIndices []uint32,
	bodyOutputSlots []uint32,
	numCarried int,
	batchSize, verifyWidth int64,
) (*pb.FunctionSubgraph, []uint32, bool) {
	verifyInvIndices, ok := collectVerifyInvariantIndices(idx, fwdOps, inputIdsSlot, pos1dSlot, numCarried)
	if !ok {
		return nil, nil, false
	}

	slotMap, symShapes, slotMeta, nextSlot := initVerifyInputs(
		idx, inputIdsSlot, pos1dSlot, verifyCarriedIndices, verifyInvIndices, numCarried, batchSize, verifyWidth,
	)
	numVerifyInputs := nextSlot

	type posSliceKey struct {
		slot uint32
		dim  int64
	}
	posStartSlots := make(map[posSliceKey]uint32)

	var outOps []*pb.FunctionOp
	for opIdx, op := range idx.ops {
		if !fwdOps[opIdx] {
			continue
		}
		cnt := max(op.GetUnpackOutputs(), 1)
		origOutMetas := make([]*pb.SlotMeta, cnt)
		for k := range cnt {
			origOutMetas[k] = idx.meta[idx.opStarts[opIdx]+k]
		}
		var (
			newOp   *pb.FunctionOp
			outSyms []symShape
			ok      bool
		)
		switch op.GetOp() {
		case csa2DecodeAttentionWorkerOp:
			newOp, outSyms, ok = widenCSA2DecodeAttentionOp(
				op, slotMap, symShapes, idx.meta, batchSize, verifyWidth,
				func(mappedPos uint32, sliceDim int64, slicedShape []int64, dtype string) uint32 {
					key := posSliceKey{slot: mappedPos, dim: sliceDim}
					if s, exists := posStartSlots[key]; exists {
						return s
					}
					s := nextSlot
					outOps = append(outOps, &pb.FunctionOp{
						Op: "aten.slice.Tensor",
						Args: []*pb.OpArg{
							opSlotArg(mappedPos),
							intOpArg(sliceDim),
							intOpArg(0),
							intOpArg(1),
							intOpArg(1),
						},
					})
					slotMeta = append(slotMeta, &pb.SlotMeta{Shape: slicedShape, Dtype: dtype})
					nextSlot++
					posStartSlots[key] = s
					return s
				},
			)
		case fp4IndexedMatvecWeightedSumWorkerOp:
			newOp, outSyms, ok = widenFP4IndexedMatvecWeightedSumOp(
				op, slotMap, symShapes, idx.meta, origOutMetas[0], batchSize, verifyWidth,
				func(mappedX uint32, shape []int64, dtype string) uint32 {
					s := nextSlot
					outOps = append(outOps, &pb.FunctionOp{
						Op:   "aten.view.default",
						Args: []*pb.OpArg{opSlotArg(mappedX), intSeqOpArg(shape)},
					})
					slotMeta = append(slotMeta, &pb.SlotMeta{Shape: shape, Dtype: dtype})
					nextSlot++
					return s
				},
			)
		default:
			newOp, outSyms, ok = widenOpForVerify(op, slotMap, symShapes, idx.meta, origOutMetas, batchSize, verifyWidth)
		}
		if !ok {
			return nil, nil, false
		}
		outOps = append(outOps, newOp)
		for k := range cnt {
			oldSlot := idx.opStarts[opIdx] + k
			slotMap[oldSlot] = nextSlot
			symShapes[oldSlot] = outSyms[k]
			slotMeta = append(slotMeta, &pb.SlotMeta{
				Shape: outSyms[k].concrete(batchSize, verifyWidth),
				Dtype: origOutMetas[k].GetDtype(),
			})
			nextSlot++
		}
	}

	targetTokensSlot, ok := appendVerifyArgmax(
		idx, logitsInfo, slotMap, symShapes, &outOps, &slotMeta, &nextSlot, batchSize, verifyWidth,
	)
	if !ok {
		return nil, nil, false
	}

	outputSlots := make([]uint32, 0, 1+len(verifyCarriedIndices))
	outputSlots = append(outputSlots, targetTokensSlot)
	for _, cIdx := range verifyCarriedIndices {
		outS, ok := slotMap[bodyOutputSlots[cIdx]]
		if !ok {
			return nil, nil, false
		}
		outputSlots = append(outputSlots, outS)
	}
	return &pb.FunctionSubgraph{
		NumInputs:   numVerifyInputs,
		Ops:         outOps,
		OutputSlots: outputSlots,
		SlotMeta:    slotMeta,
	}, verifyInvIndices, true
}

func collectVerifyInvariantIndices(
	idx *bodySlotIndex,
	fwdOps map[int]bool,
	inputIdsSlot, pos1dSlot uint32,
	numCarried int,
) ([]uint32, bool) {
	invUsed := make(map[int]bool)
	for opIdx, op := range idx.ops {
		if !fwdOps[opIdx] {
			continue
		}
		inSlots, ok := collectOpValueSlots(op, idx.opStarts[opIdx])
		if !ok {
			return nil, false
		}
		for _, s := range inSlots {
			if s == inputIdsSlot || s == pos1dSlot {
				continue
			}
			if int(s) >= numCarried && int(s) < idx.numInputs {
				invUsed[int(s)-numCarried] = true
			}
		}
	}
	out := make([]uint32, 0, len(invUsed))
	for invIdx := range invUsed {
		out = append(out, uint32(invIdx))
	}
	slices.Sort(out)
	return out, true
}

func initVerifyInputs(
	idx *bodySlotIndex,
	inputIdsSlot, pos1dSlot uint32,
	verifyCarriedIndices, verifyInvIndices []uint32,
	numCarried int,
	batchSize, verifyWidth int64,
) (map[uint32]uint32, map[uint32]symShape, []*pb.SlotMeta, uint32) {
	slotMap := make(map[uint32]uint32, 2+len(verifyCarriedIndices)+len(verifyInvIndices))
	symShapes := make(map[uint32]symShape, len(idx.meta))
	slotMeta := make([]*pb.SlotMeta, 0, 2+len(verifyCarriedIndices)+len(verifyInvIndices))

	slotMap[inputIdsSlot] = 0
	symShapes[inputIdsSlot] = symShape{{symConst, batchSize}, {symM, 1}}
	slotMeta = append(slotMeta, &pb.SlotMeta{
		Shape: []int64{batchSize, verifyWidth},
		Dtype: idx.meta[inputIdsSlot].GetDtype(),
	})

	slotMap[pos1dSlot] = 1
	symShapes[pos1dSlot] = symShape{{symM, 1}}
	slotMeta = append(slotMeta, &pb.SlotMeta{
		Shape: []int64{verifyWidth},
		Dtype: idx.meta[pos1dSlot].GetDtype(),
	})

	nextSlot := uint32(2)
	for _, cIdx := range verifyCarriedIndices {
		slotMap[cIdx] = nextSlot
		symShapes[cIdx] = constSymShape(idx.meta[cIdx].GetShape())
		slotMeta = append(slotMeta, proto.CloneOf(idx.meta[cIdx]))
		nextSlot++
	}
	for _, invIdx := range verifyInvIndices {
		oldSlot := uint32(numCarried) + invIdx
		slotMap[oldSlot] = nextSlot
		symShapes[oldSlot] = constSymShape(idx.meta[oldSlot].GetShape())
		slotMeta = append(slotMeta, proto.CloneOf(idx.meta[oldSlot]))
		nextSlot++
	}
	return slotMap, symShapes, slotMeta, nextSlot
}

func appendVerifyArgmax(
	idx *bodySlotIndex,
	logitsInfo verifyLogitsInfo,
	slotMap map[uint32]uint32,
	symShapes map[uint32]symShape,
	outOps *[]*pb.FunctionOp,
	slotMeta *[]*pb.SlotMeta,
	nextSlot *uint32,
	batchSize, verifyWidth int64,
) (uint32, bool) {
	logitsSym := symShapes[logitsInfo.logitsSlot]
	logitsArgSlot, ok := slotMap[logitsInfo.logitsSlot]
	if !ok {
		return 0, false
	}
	logitsDtype := idx.meta[logitsInfo.logitsSlot].GetDtype()
	emit := func(op *pb.FunctionOp, metas ...*pb.SlotMeta) uint32 {
		start := *nextSlot
		*outOps = append(*outOps, op)
		*slotMeta = append(*slotMeta, metas...)
		*nextSlot += uint32(len(metas))
		return start
	}

	var vocabSize int64
	switch {
	case len(logitsSym) == 3 && logitsSym[0] == (symDim{symConst, batchSize}) &&
		logitsSym[1].kind == symM && logitsSym[2].kind == symConst:
		vocabSize = logitsSym[2].val
	case len(logitsSym) == 2 && logitsSym[0] == (symDim{symBM, batchSize}) && logitsSym[1].kind == symConst:
		vocabSize = logitsSym[1].val
		logitsArgSlot = emit(&pb.FunctionOp{
			Op:   "aten.view.default",
			Args: []*pb.OpArg{opSlotArg(logitsArgSlot), intSeqOpArg([]int64{batchSize, verifyWidth, vocabSize})},
		}, &pb.SlotMeta{
			Shape: []int64{batchSize, verifyWidth, vocabSize},
			Dtype: logitsDtype,
		})
	default:
		return 0, false
	}

	if logitsInfo.logitsCastOp != nil {
		casted := proto.CloneOf(logitsInfo.logitsCastOp)
		casted.Args[0] = opSlotArg(logitsArgSlot)
		logitsDtype = extractCastDtype(casted, logitsDtype)
		logitsArgSlot = emit(casted, &pb.SlotMeta{
			Shape: []int64{batchSize, verifyWidth, vocabSize},
			Dtype: logitsDtype,
		})
	}

	if logitsInfo.tpShardSize > 0 {
		if vocabSize != logitsInfo.tpShardSize || logitsInfo.tpWorldSize <= 1 {
			return 0, false
		}
		keepShape := []int64{batchSize, verifyWidth, 1}
		gatherShape := []int64{batchSize, verifyWidth, logitsInfo.tpWorldSize}
		maxStart := emit(&pb.FunctionOp{
			Op:            "aten.max.dim",
			Args:          []*pb.OpArg{opSlotArg(logitsArgSlot), intOpArg(-1), boolOpArg(true)},
			UnpackOutputs: 2,
		},
			&pb.SlotMeta{Shape: slices.Clone(keepShape), Dtype: logitsDtype},
			&pb.SlotMeta{Shape: slices.Clone(keepShape), Dtype: "int64"},
		)
		gVals := emit(&pb.FunctionOp{
			Op:   TPAllGatherOp,
			Args: []*pb.OpArg{opSlotArg(maxStart), intOpArg(-1)},
		}, &pb.SlotMeta{Shape: slices.Clone(gatherShape), Dtype: logitsDtype})
		gIdx := emit(&pb.FunctionOp{
			Op:   TPAllGatherOp,
			Args: []*pb.OpArg{opSlotArg(maxStart + 1), intOpArg(-1)},
		}, &pb.SlotMeta{Shape: slices.Clone(gatherShape), Dtype: "int64"})
		bestRank := emit(&pb.FunctionOp{
			Op:   "aten.argmax.default",
			Args: []*pb.OpArg{opSlotArg(gVals), intOpArg(-1), boolOpArg(true)},
		}, &pb.SlotMeta{Shape: slices.Clone(keepShape), Dtype: "int64"})
		winLocal := emit(&pb.FunctionOp{
			Op:   "aten.gather.default",
			Args: []*pb.OpArg{opSlotArg(gIdx), intOpArg(-1), opSlotArg(bestRank)},
		}, &pb.SlotMeta{Shape: slices.Clone(keepShape), Dtype: "int64"})
		rankOff := emit(&pb.FunctionOp{
			Op:   "aten.mul.Scalar",
			Args: []*pb.OpArg{opSlotArg(bestRank), intOpArg(logitsInfo.tpShardSize)},
		}, &pb.SlotMeta{Shape: slices.Clone(keepShape), Dtype: "int64"})
		sumSlot := emit(&pb.FunctionOp{
			Op:   "aten.add.Tensor",
			Args: []*pb.OpArg{opSlotArg(rankOff), opSlotArg(winLocal)},
		}, &pb.SlotMeta{Shape: slices.Clone(keepShape), Dtype: "int64"})
		targetTokensSlot := emit(&pb.FunctionOp{
			Op:   "aten.squeeze.dim",
			Args: []*pb.OpArg{opSlotArg(sumSlot), intOpArg(-1)},
		}, &pb.SlotMeta{Shape: []int64{batchSize, verifyWidth}, Dtype: "int64"})
		return targetTokensSlot, true
	}

	targetTokensSlot := emit(&pb.FunctionOp{
		Op: "aten.argmax.default",
		Args: []*pb.OpArg{
			opSlotArg(logitsArgSlot),
			{Kind: &pb.OpArg_IntVal{IntVal: -1}},
		},
	}, &pb.SlotMeta{
		Shape: []int64{batchSize, verifyWidth},
		Dtype: "int64",
	})
	return targetTokensSlot, true
}

func extractCastDtype(castOp *pb.FunctionOp, fallback string) string {
	for _, kw := range castOp.GetKwargs() {
		if kw.GetName() == "dtype" {
			if dv, ok := kw.GetValue().GetKind().(*pb.OpArg_DtypeVal); ok && dv.DtypeVal != "" {
				return dv.DtypeVal
			}
		}
	}
	if len(castOp.GetArgs()) >= 2 {
		if dv, ok := castOp.GetArgs()[1].GetKind().(*pb.OpArg_DtypeVal); ok && dv.DtypeVal != "" {
			return dv.DtypeVal
		}
	}
	return fallback
}

func widenOpForVerify(
	op *pb.FunctionOp,
	slotMap map[uint32]uint32,
	symShapes map[uint32]symShape,
	origMeta []*pb.SlotMeta,
	origOutMetas []*pb.SlotMeta,
	batchSize, verifyWidth int64,
) (*pb.FunctionOp, []symShape, bool) {
	remapped, ok := remapFunctionOp(op, slotMap)
	if !ok {
		return nil, nil, false
	}
	name := op.GetOp()
	switch {
	case constFactoryVerifyOps[name]:
		return remapped, []symShape{constSymShape(origOutMetas[0].GetShape())}, true
	case unaryVerifyOps[name]:
		s, ok := argAtSlot(op, 0)
		if !ok {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(symShapes[s])}, true
	case binaryVerifyOps[name]:
		return widenBinaryOp(op, remapped, symShapes)
	}
	switch name {
	case "aten.where.self":
		return widenWhereOp(op, remapped, symShapes)
	case "aten.embedding.default", hostEmbeddingWorkerOp, "aten.t.default", "aten.mm.default", "aten.addmm.default", "aten.bmm.default", "aten.linear.default":
		return widenLinearOrEmbedOp(op, remapped, symShapes, origOutMetas[0])
	case TPAllGatherOp:
		return widenTPAllGatherOp(op, remapped, symShapes, origOutMetas[0])
	case TPAllReduceSumOp:
		b, ok := bindOp(op, TPAllReduceSumOp, 0, "x", "prefetch_w0", "prefetch_w1")
		if !ok {
			return nil, nil, false
		}
		s, okS := argSlot(b[0])
		if !okS || !optionalInvariantPrefetchArgsValid(b[1:], symShapes) {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(symShapes[s])}, true
	case fp8BlockLinearWorkerOp, fp8BlockLinearSwiGLUWorkerOp:
		return widenFP8BlockLinearOp(op, remapped, symShapes, origOutMetas[0])
	case bf16MatvecWorkerOp:
		return widenBF16MatvecOp(op, remapped, symShapes, origOutMetas[0])
	case fp4IndexedMatvecWorkerOp, fp4IndexedMatvecSwiGLUWorkerOp:
		return widenFP4IndexedMatvecOp(op, remapped, symShapes, origOutMetas[0])
	case fp4IndexedMatvecWeightedSumWorkerOp:
		return widenFP4IndexedMatvecWeightedSumOp(op, slotMap, symShapes, origMeta, origOutMetas[0], batchSize, verifyWidth, nil)
	case hcMixesWorkerOp, hcPreRMSNormWorkerOp, hcPostResidualWorkerOp, hcPostPreRMSNormWorkerOp, tpAllReduceHCPostPreRMSNormWorkerOp:
		return widenHCOp(op, remapped, symShapes, origOutMetas)
	case moeRouterTopKWorkerOp:
		return widenMoERouterTopKOp(op, remapped, symShapes, origOutMetas)
	case "aten.unsqueeze.default", "aten.squeeze.dim", "aten.transpose.int", "aten.permute.default":
		return widenAxisOp(op, remapped, symShapes)
	case "aten.mean.dim", "aten.sum.dim_IntList", "aten.amax.default", "aten.any.dim":
		return widenReductionOp(op, remapped, symShapes)
	case "aten.cumsum.default":
		return widenCumsumOp(op, remapped, symShapes)
	case "aten.constant_pad_nd.default":
		return widenConstantPadNdOp(op, remapped, symShapes, origOutMetas[0])
	case "aten.index.Tensor", "aten.index_select.default":
		return widenIndexOp(op, remapped, symShapes, origMeta, origOutMetas[0], batchSize)
	case "aten.cat.default":
		return widenCatOp(op, remapped, symShapes, origOutMetas[0])
	case "aten.split.Tensor", "aten.split_with_sizes.default":
		return widenSplitOp(op, remapped, symShapes, origOutMetas)
	case "aten.slice.Tensor":
		return widenSliceOp(op, remapped, symShapes, origOutMetas[0])
	case "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default":
		return widenViewOp(op, remapped, symShapes, origOutMetas[0], batchSize, verifyWidth)
	case "aten.expand.default":
		return widenExpandOp(op, remapped, symShapes, origOutMetas[0], verifyWidth)
	case "aten.index_copy_.default", "aten.index_copy.default",
		"aten.scaled_dot_product_attention.default", "vxpu.gqa_attention.default",
		"vxpu.fused_add_rmsnorm.default":
		return widenAttentionOrKVOp(op, remapped, symShapes)
	default:
		return nil, nil, false
	}
}

func argAtSlot(op *pb.FunctionOp, pos int) (uint32, bool) {
	if pos >= len(op.GetArgs()) {
		return 0, false
	}
	return argSlot(op.GetArgs()[pos])
}

func widenBinaryOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape) (*pb.FunctionOp, []symShape, bool) {
	s0, ok0 := argAtSlot(op, 0)
	s1, ok1 := argAtSlot(op, 1)
	switch {
	case ok0 && ok1:
		out, ok := broadcastSymShapes(symShapes[s0], symShapes[s1])
		if !ok {
			return nil, nil, false
		}
		return remapped, []symShape{out}, true
	case ok0:
		return remapped, []symShape{slices.Clone(symShapes[s0])}, true
	case ok1:
		return remapped, []symShape{slices.Clone(symShapes[s1])}, true
	default:
		return nil, nil, false
	}
}

func widenWhereOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape) (*pb.FunctionOp, []symShape, bool) {
	s0, ok0 := argAtSlot(op, 0)
	s1, ok1 := argAtSlot(op, 1)
	s2, ok2 := argAtSlot(op, 2)
	if !ok0 || !ok1 || !ok2 {
		return nil, nil, false
	}
	tmp, ok := broadcastSymShapes(symShapes[s0], symShapes[s1])
	if !ok {
		return nil, nil, false
	}
	out, ok := broadcastSymShapes(tmp, symShapes[s2])
	if !ok {
		return nil, nil, false
	}
	return remapped, []symShape{out}, true
}

func widenLinearOrEmbedOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, outMeta *pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	switch op.GetOp() {
	case "aten.embedding.default", hostEmbeddingWorkerOp:
		wSlot, okW := argAtSlot(op, 0)
		iSlot, okI := argAtSlot(op, 1)
		if !okW || !okI || len(symShapes[wSlot]) != 2 || symShapes[wSlot].hasDynamic() {
			return nil, nil, false
		}
		return remapped, []symShape{append(slices.Clone(symShapes[iSlot]), symShapes[wSlot][1])}, true
	case "aten.t.default":
		s, ok := argAtSlot(op, 0)
		if !ok || symShapes[s].hasDynamic() {
			return nil, nil, false
		}
		return remapped, []symShape{constSymShape(outMeta.GetShape())}, true
	case "aten.mm.default":
		aSlot, okA := argAtSlot(op, 0)
		bSlot, okB := argAtSlot(op, 1)
		if !okA || !okB {
			return nil, nil, false
		}
		aSym, bSym := symShapes[aSlot], symShapes[bSlot]
		if len(aSym) != 2 || len(bSym) != 2 || aSym[1].kind != symConst || bSym.hasDynamic() {
			return nil, nil, false
		}
		return remapped, []symShape{{aSym[0], bSym[1]}}, true
	case "aten.addmm.default":
		biasSlot, ok0 := argAtSlot(op, 0)
		aSlot, ok1 := argAtSlot(op, 1)
		bSlot, ok2 := argAtSlot(op, 2)
		if !ok0 || !ok1 || !ok2 {
			return nil, nil, false
		}
		biasSym, aSym, bSym := symShapes[biasSlot], symShapes[aSlot], symShapes[bSlot]
		if biasSym.hasDynamic() || len(aSym) != 2 || len(bSym) != 2 || aSym[1].kind != symConst || bSym.hasDynamic() {
			return nil, nil, false
		}
		return remapped, []symShape{{aSym[0], bSym[1]}}, true
	case "aten.bmm.default":
		aSlot, okA := argAtSlot(op, 0)
		bSlot, okB := argAtSlot(op, 1)
		if !okA || !okB {
			return nil, nil, false
		}
		aSym, bSym := symShapes[aSlot], symShapes[bSlot]
		if len(aSym) != 3 || len(bSym) != 3 || aSym[0] != bSym[0] || aSym[2] != bSym[1] || aSym[2].kind != symConst || bSym.hasDynamic() {
			return nil, nil, false
		}
		return remapped, []symShape{{aSym[0], aSym[1], bSym[2]}}, true
	case "aten.linear.default":
		xSlot, okX := argAtSlot(op, 0)
		wSlot, okW := argAtSlot(op, 1)
		if !okX || !okW {
			return nil, nil, false
		}
		xSym, wSym := symShapes[xSlot], symShapes[wSlot]
		if len(xSym) < 2 || xSym[len(xSym)-1].kind != symConst || len(wSym) != 2 || wSym.hasDynamic() {
			return nil, nil, false
		}
		out := slices.Clone(xSym)
		out[len(out)-1] = wSym[0]
		return remapped, []symShape{out}, true
	default:
		return nil, nil, false
	}
}

func argSymShapes(args []*pb.OpArg, count int, symShapes map[uint32]symShape) ([]symShape, bool) {
	if len(args) < count {
		return nil, false
	}
	out := make([]symShape, count)
	for i := range count {
		s, ok := argSlot(args[i])
		if !ok {
			return nil, false
		}
		out[i] = symShapes[s]
	}
	return out, true
}

func widenTPAllGatherOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, outMeta *pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	b, ok := bindOp(op, TPAllGatherOp, 0, "x", "dim")
	if !ok {
		return nil, nil, false
	}
	syms, ok := argSymShapes(b, 1, symShapes)
	if !ok || len(syms[0]) == 0 || len(outMeta.GetShape()) != len(syms[0]) {
		return nil, nil, false
	}
	inSym := syms[0]
	dim := len(inSym) - 1
	if b[1] != nil && !isNoneArg(b[1]) {
		if dim, ok = argNormDim(b[1], len(inSym)); !ok {
			return nil, nil, false
		}
	}
	outDim := outMeta.GetShape()[dim]
	if inSym[dim].kind != symConst || inSym[dim].val <= 0 || outDim < inSym[dim].val || outDim%inSym[dim].val != 0 {
		return nil, nil, false
	}
	out := slices.Clone(inSym)
	out[dim] = symDim{kind: symConst, val: outDim}
	return remapped, []symShape{out}, true
}

func widenFP8BlockLinearOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, outMeta *pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	isSwiGLU := op.GetOp() == fp8BlockLinearSwiGLUWorkerOp
	params := []string{"x", "weight", "weight_scale_inv", "bias", "block_n", "block_k"}
	if isSwiGLU {
		params = append(params, "swiglu_limit")
	}
	params = append(params, "side_stream")
	b, ok := bindOp(op, op.GetOp(), 0, params...)
	if !ok || (b[len(params)-1] != nil && !isKind[*pb.OpArg_BoolVal](b[len(params)-1])) {
		return nil, nil, false
	}
	syms, ok := argSymShapes(b, 3, symShapes)
	if !ok {
		return nil, nil, false
	}
	xSym, wSym, scSym := syms[0], syms[1], syms[2]
	if len(xSym) < 2 || xSym[len(xSym)-1].kind != symConst || len(wSym) != 2 || wSym.hasDynamic() ||
		wSym[1] != xSym[len(xSym)-1] || len(scSym) != 2 || scSym.hasDynamic() {
		return nil, nil, false
	}
	if b[3] != nil && !isNoneArg(b[3]) {
		bSlot, okB := argSlot(b[3])
		if !okB || len(symShapes[bSlot]) != 1 || symShapes[bSlot].hasDynamic() || symShapes[bSlot][0] != wSym[0] {
			return nil, nil, false
		}
	}
	outN := wSym[0].val
	if isSwiGLU {
		if outN <= 0 || outN%2 != 0 {
			return nil, nil, false
		}
		outN /= 2
	}
	out := slices.Clone(xSym)
	out[len(out)-1] = symDim{kind: symConst, val: outN}
	if len(outMeta.GetShape()) != len(out) || outMeta.GetShape()[len(out)-1] != outN {
		return nil, nil, false
	}
	return remapped, []symShape{out}, true
}

func widenBF16MatvecOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, outMeta *pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	b, ok := bindOp(op, bf16MatvecWorkerOp, 0, "x", "weight", "bias")
	if !ok {
		return nil, nil, false
	}
	syms, ok := argSymShapes(b, 2, symShapes)
	if !ok || syms[1].hasDynamic() {
		return nil, nil, false
	}
	xSym, wSym := syms[0], syms[1]
	var out symShape
	switch len(wSym) {
	case 2:
		if len(xSym) < 2 || xSym[len(xSym)-1] != wSym[1] {
			return nil, nil, false
		}
		if b[2] != nil && !isNoneArg(b[2]) {
			bSlot, okB := argSlot(b[2])
			if !okB || len(symShapes[bSlot]) != 1 || symShapes[bSlot].hasDynamic() || symShapes[bSlot][0] != wSym[0] {
				return nil, nil, false
			}
		}
		out = slices.Clone(xSym)
		out[len(out)-1] = wSym[0]
	case 3:
		if len(xSym) != 3 || xSym[0] != wSym[0] || xSym[2] != wSym[2] {
			return nil, nil, false
		}
		if b[2] != nil && !isNoneArg(b[2]) {
			bSlot, okB := argSlot(b[2])
			if !okB || symShapes[bSlot].hasDynamic() {
				return nil, nil, false
			}
			bSym := symShapes[bSlot]
			if !(len(bSym) == 1 && bSym[0] == wSym[1]) && !(len(bSym) == 2 && bSym[0] == wSym[0] && bSym[1] == wSym[1]) {
				return nil, nil, false
			}
		}
		out = symShape{xSym[0], xSym[1], wSym[1]}
	default:
		return nil, nil, false
	}
	if len(outMeta.GetShape()) != len(out) || outMeta.GetShape()[len(out)-1] != out[len(out)-1].val {
		return nil, nil, false
	}
	return remapped, []symShape{out}, true
}

func widenFP4IndexedMatvecOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, outMeta *pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	isSwiGLU := op.GetOp() == fp4IndexedMatvecSwiGLUWorkerOp
	params := []string{"x", "packed_weight", "scale", "expert_indices"}
	if isSwiGLU {
		params = append(params, "swiglu_limit")
	}
	b, ok := bindOp(op, op.GetOp(), 0, params...)
	if !ok {
		return nil, nil, false
	}
	syms, ok := argSymShapes(b, 4, symShapes)
	if !ok {
		return nil, nil, false
	}
	xSym, wSym, scSym, idxSym := syms[0], syms[1], syms[2], syms[3]
	if (len(xSym) != 2 && len(xSym) != 3) || xSym[len(xSym)-1].kind != symConst ||
		len(wSym) != 3 || wSym.hasDynamic() || wSym[2].val*2 != xSym[len(xSym)-1].val ||
		len(scSym) != 3 || scSym.hasDynamic() || scSym[0] != wSym[0] || scSym[1] != wSym[1] ||
		len(idxSym) != 2 || idxSym[0] != xSym[0] || idxSym[1].kind != symConst ||
		(len(xSym) == 3 && xSym[1] != idxSym[1]) {
		return nil, nil, false
	}
	outN := wSym[1].val
	if isSwiGLU {
		if outN%2 != 0 {
			return nil, nil, false
		}
		outN /= 2
	}
	out := symShape{xSym[0], idxSym[1], {kind: symConst, val: outN}}
	if len(outMeta.GetShape()) != 3 || outMeta.GetShape()[1] != idxSym[1].val || outMeta.GetShape()[2] != outN {
		return nil, nil, false
	}
	return remapped, []symShape{out}, true
}

func widenFP4IndexedMatvecWeightedSumOp(
	op *pb.FunctionOp,
	slotMap map[uint32]uint32,
	symShapes map[uint32]symShape,
	origMeta []*pb.SlotMeta,
	outMeta *pb.SlotMeta,
	batchSize, verifyWidth int64,
	emitView func(mappedX uint32, shape []int64, dtype string) uint32,
) (*pb.FunctionOp, []symShape, bool) {
	remapped, ok := remapFunctionOp(op, slotMap)
	if !ok {
		return nil, nil, false
	}
	b, ok := bindOp(op, fp4IndexedMatvecWeightedSumWorkerOp, 0,
		"x", "packed_weight", "scale", "expert_indices", "expert_weights", "residual", "wait_side_stream")
	if !ok || (b[6] != nil && !isKind[*pb.OpArg_BoolVal](b[6])) {
		return nil, nil, false
	}
	syms, ok := argSymShapes(b, 5, symShapes)
	if !ok {
		return nil, nil, false
	}
	xSym, wSym, scSym, idxSym, wtSym := syms[0], syms[1], syms[2], syms[3], syms[4]
	if len(wSym) != 3 || wSym.hasDynamic() || wSym[0].val <= 0 || wSym[1].val <= 0 || wSym[2].val <= 0 ||
		len(scSym) != 3 || scSym.hasDynamic() || scSym[0] != wSym[0] || scSym[1] != wSym[1] ||
		scSym[2].val <= 0 || (wSym[2].val*2)%scSym[2].val != 0 ||
		len(idxSym) != 2 || idxSym[1].kind != symConst || idxSym[1].val <= 0 ||
		!slices.Equal(wtSym, idxSym) {
		return nil, nil, false
	}
	kDim := symDim{kind: symConst, val: wSym[2].val * 2}
	if len(xSym) < 2 || len(xSym) > 4 || xSym[len(xSym)-1] != kDim {
		return nil, nil, false
	}
	if b[5] != nil && !isNoneArg(b[5]) {
		resSlot, okR := argSlot(b[5])
		if !okR {
			return nil, nil, false
		}
		resSym := symShapes[resSlot]
		if len(resSym) != 2 || resSym[0] != idxSym[0] || resSym[1] != wSym[1] {
			return nil, nil, false
		}
	}
	switch len(xSym) {
	case 2:
		if emitView != nil && xSym[0].kind == symBM && idxSym[0].kind == symBM && xSym[0].val == idxSym[0].val*idxSym[1].val {
			origXSlot, okX := argSlot(b[0])
			if !okX {
				return nil, nil, false
			}
			viewShape := (symShape{idxSym[0], idxSym[1], xSym[1]}).concrete(batchSize, verifyWidth)
			viewSlot := emitView(slotMap[origXSlot], viewShape, origMeta[origXSlot].GetDtype())
			if !setOpSlotArg(remapped, 0, "x", viewSlot) {
				return nil, nil, false
			}
		} else if !(idxSym[0] == (symDim{symConst, 1}) && xSym[0] == idxSym[1]) {
			return nil, nil, false
		}
	case 3:
		if xSym[0] != idxSym[0] || xSym[1] != idxSym[1] {
			return nil, nil, false
		}
	case 4:
		if xSym[2] != idxSym[1] {
			return nil, nil, false
		}
		dynMatch := xSym[0] == (symDim{symConst, batchSize}) && xSym[1].kind == symM &&
			(idxSym[0] == (symDim{symBM, batchSize}) || (batchSize == 1 && idxSym[0].kind == symM))
		constMatch := xSym[0].kind == symConst && xSym[1].kind == symConst &&
			idxSym[0].kind == symConst && xSym[0].val*xSym[1].val == idxSym[0].val
		if !dynMatch && !constMatch {
			return nil, nil, false
		}
	}
	out := symShape{idxSym[0], wSym[1]}
	if len(outMeta.GetShape()) != 2 || outMeta.GetShape()[1] != wSym[1].val ||
		(idxSym[0].kind == symConst && outMeta.GetShape()[0] != idxSym[0].val) ||
		(idxSym[0].kind == symM && outMeta.GetShape()[0] != 1) ||
		(idxSym[0].kind == symBM && outMeta.GetShape()[0] != idxSym[0].val && outMeta.GetShape()[0] != batchSize) {
		return nil, nil, false
	}
	return remapped, []symShape{out}, true
}

func setOpSlotArg(op *pb.FunctionOp, pos int, name string, slot uint32) bool {
	if len(op.Args) > pos {
		op.Args[pos] = opSlotArg(slot)
		return true
	}
	for _, kw := range op.Kwargs {
		if kw.GetName() == name {
			kw.Value = opSlotArg(slot)
			return true
		}
	}
	return false
}

func widenHCOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, origOutMetas []*pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	switch op.GetOp() {
	case hcMixesWorkerOp:
		b, ok := bindOp(op, hcMixesWorkerOp, 3, "x", "hc_fn", "hc_scale", "hc_base", "hc_sinkhorn_iters", "norm_eps", "hc_eps", "side_stream")
		if !ok || len(origOutMetas) != 3 || (b[7] != nil && !isKind[*pb.OpArg_BoolVal](b[7])) {
			return nil, nil, false
		}
		syms, ok := argSymShapes(b, 4, symShapes)
		if !ok {
			return nil, nil, false
		}
		xSym, fnSym, scSym, baseSym := syms[0], syms[1], syms[2], syms[3]
		if len(xSym) < 2 || xSym[len(xSym)-2].kind != symConst || xSym[len(xSym)-1].kind != symConst ||
			len(fnSym) != 2 || fnSym.hasDynamic() || len(scSym) != 1 || scSym.hasDynamic() || len(baseSym) != 1 || baseSym.hasDynamic() {
			return nil, nil, false
		}
		lead, hcDim := xSym[:len(xSym)-2], xSym[len(xSym)-2]
		mixOut := append(slices.Clone(lead), hcDim)
		combOut := append(slices.Clone(lead), hcDim, hcDim)
		if !hcOutMetaTrailingMatches(origOutMetas[0], len(mixOut), hcDim.val) ||
			!hcOutMetaTrailingMatches(origOutMetas[1], len(mixOut), hcDim.val) ||
			!hcOutMetaTrailingMatches(origOutMetas[2], len(combOut), hcDim.val, hcDim.val) {
			return nil, nil, false
		}
		return remapped, []symShape{mixOut, slices.Clone(mixOut), combOut}, true
	case hcPreRMSNormWorkerOp:
		b, ok := bindOp(op, hcPreRMSNormWorkerOp, 0, "x", "pre_mix", "weight", "eps")
		if !ok {
			return nil, nil, false
		}
		syms, ok := argSymShapes(b, 3, symShapes)
		if !ok {
			return nil, nil, false
		}
		xSym, preSym, wSym := syms[0], syms[1], syms[2]
		if len(xSym) < 2 || xSym[len(xSym)-2].kind != symConst || xSym[len(xSym)-1].kind != symConst ||
			!slices.Equal(preSym, xSym[:len(xSym)-1]) || len(wSym) != 1 || wSym.hasDynamic() || wSym[0] != xSym[len(xSym)-1] {
			return nil, nil, false
		}
		out := append(slices.Clone(xSym[:len(xSym)-2]), xSym[len(xSym)-1])
		if !hcOutMetaTrailingMatches(origOutMetas[0], len(out), xSym[len(xSym)-1].val) {
			return nil, nil, false
		}
		return remapped, []symShape{out}, true
	case hcPostResidualWorkerOp:
		b, ok := bindOp(op, hcPostResidualWorkerOp, 0, "y", "residual", "post", "comb")
		if !ok {
			return nil, nil, false
		}
		syms, ok := argSymShapes(b, 4, symShapes)
		if !ok || !hcPostInputsMatch(syms[0], syms[1], syms[2], syms[3]) ||
			!hcOutMetaTrailingMatches(origOutMetas[0], len(syms[1]), syms[1][len(syms[1])-2].val, syms[1][len(syms[1])-1].val) {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(syms[1])}, true
	case hcPostPreRMSNormWorkerOp, tpAllReduceHCPostPreRMSNormWorkerOp:
		var b []*pb.OpArg
		var ok bool
		if op.GetOp() == tpAllReduceHCPostPreRMSNormWorkerOp {
			b, ok = bindOp(op, op.GetOp(), 2, "y", "residual", "post_mix", "comb_mix", "pre_mix", "weight", "eps", "wait_side_stream", "prefetch_w0", "prefetch_w1")
		} else {
			b, ok = bindOp(op, op.GetOp(), 2, "y", "residual", "post", "comb", "pre_mix", "weight", "eps", "wait_side_stream")
		}
		if !ok || len(origOutMetas) != 2 || (b[7] != nil && !isKind[*pb.OpArg_BoolVal](b[7])) {
			return nil, nil, false
		}
		if op.GetOp() == tpAllReduceHCPostPreRMSNormWorkerOp && !optionalInvariantPrefetchArgsValid(b[8:], symShapes) {
			return nil, nil, false
		}
		syms, ok := argSymShapes(b, 6, symShapes)
		if !ok {
			return nil, nil, false
		}
		rSym, preSym, wSym := syms[1], syms[4], syms[5]
		if !hcPostInputsMatch(syms[0], rSym, syms[2], syms[3]) ||
			!slices.Equal(preSym, rSym[:len(rSym)-1]) || len(wSym) != 1 || wSym.hasDynamic() || wSym[0] != rSym[len(rSym)-1] {
			return nil, nil, false
		}
		normedOut := append(slices.Clone(rSym[:len(rSym)-2]), rSym[len(rSym)-1])
		if !hcOutMetaTrailingMatches(origOutMetas[0], len(rSym), rSym[len(rSym)-2].val, rSym[len(rSym)-1].val) ||
			!hcOutMetaTrailingMatches(origOutMetas[1], len(normedOut), rSym[len(rSym)-1].val) {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(rSym), normedOut}, true
	default:
		return nil, nil, false
	}
}

func optionalInvariantPrefetchArgsValid(args []*pb.OpArg, symShapes map[uint32]symShape) bool {
	for _, a := range args {
		if isNoneArg(a) {
			continue
		}
		s, ok := argSlot(a)
		if !ok {
			return false
		}
		sh, exists := symShapes[s]
		if !exists || sh.hasDynamic() {
			return false
		}
	}
	return true
}

func hcOutMetaTrailingMatches(m *pb.SlotMeta, wantRank int, trailing ...int64) bool {
	sh := m.GetShape()
	if len(sh) != wantRank || len(trailing) > wantRank {
		return false
	}
	return slices.Equal(sh[wantRank-len(trailing):], trailing)
}

func hcPostInputsMatch(ySym, rSym, postSym, combSym symShape) bool {
	if len(rSym) < 2 || rSym[len(rSym)-2].kind != symConst || rSym[len(rSym)-1].kind != symConst {
		return false
	}
	lead, hcDim, hDim := rSym[:len(rSym)-2], rSym[len(rSym)-2], rSym[len(rSym)-1]
	return slices.Equal(ySym, append(slices.Clone(lead), hDim)) &&
		slices.Equal(postSym, append(slices.Clone(lead), hcDim)) &&
		slices.Equal(combSym, append(slices.Clone(lead), hcDim, hcDim))
}

func widenMoERouterTopKOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, origOutMetas []*pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	b, ok := bindOp(op, moeRouterTopKWorkerOp, 2, "x", "weight", "e_score_correction_bias", "top_k", "scoring_func", "gate_temp", "norm_topk_prob", "routed_scaling_factor")
	if !ok || len(origOutMetas) != 2 {
		return nil, nil, false
	}
	syms, ok := argSymShapes(b, 3, symShapes)
	topK, okK := argInt(b[3])
	if !ok || !okK || topK < 1 {
		return nil, nil, false
	}
	xSym, wSym, bSym := syms[0], syms[1], syms[2]
	if len(xSym) < 1 || xSym[len(xSym)-1].kind != symConst ||
		len(wSym) != 2 || wSym.hasDynamic() || wSym[1] != xSym[len(xSym)-1] ||
		len(bSym) != 1 || bSym.hasDynamic() || bSym[0] != wSym[0] || topK > wSym[0].val {
		return nil, nil, false
	}
	out := append(slices.Clone(xSym[:len(xSym)-1]), symDim{kind: symConst, val: topK})
	for _, m := range origOutMetas {
		if len(m.GetShape()) != len(out) || m.GetShape()[len(out)-1] != topK {
			return nil, nil, false
		}
	}
	return remapped, []symShape{out, slices.Clone(out)}, true
}

func widenAxisOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape) (*pb.FunctionOp, []symShape, bool) {
	switch op.GetOp() {
	case "aten.unsqueeze.default":
		b, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim")
		if !ok {
			return nil, nil, false
		}
		s, okS := argSlot(b[0])
		d, okD := argInt(b[1])
		if !okS || !okD {
			return nil, nil, false
		}
		inSym := symShapes[s]
		rank := len(inSym) + 1
		if d < 0 {
			d += int64(rank)
		}
		if d < 0 || int(d) > len(inSym) {
			return nil, nil, false
		}
		out := make(symShape, 0, rank)
		out = append(out, inSym[:d]...)
		out = append(out, symDim{kind: symConst, val: 1})
		out = append(out, inSym[d:]...)
		return remapped, []symShape{out}, true
	case "aten.squeeze.dim":
		b, ok := bindOp(op, "aten.squeeze.dim", 0, "self", "dim")
		if !ok {
			return nil, nil, false
		}
		s, okS := argSlot(b[0])
		d, okD := argNormDim(b[1], len(symShapes[s]))
		if !okS || !okD {
			return nil, nil, false
		}
		inSym := symShapes[s]
		if inSym[d].kind != symConst || inSym[d].val != 1 {
			return nil, nil, false
		}
		return remapped, []symShape{append(slices.Clone(inSym[:d]), inSym[d+1:]...)}, true
	case "aten.transpose.int":
		b, ok := bindOp(op, "aten.transpose.int", 0, "self", "dim0", "dim1")
		if !ok {
			return nil, nil, false
		}
		s, okS := argSlot(b[0])
		inSym := symShapes[s]
		d0, ok0 := argNormDim(b[1], len(inSym))
		d1, ok1 := argNormDim(b[2], len(inSym))
		if !okS || !ok0 || !ok1 {
			return nil, nil, false
		}
		out := slices.Clone(inSym)
		out[d0], out[d1] = out[d1], out[d0]
		return remapped, []symShape{out}, true
	case "aten.permute.default":
		b, ok := bindOp(op, "aten.permute.default", 0, "self", "dims")
		if !ok {
			return nil, nil, false
		}
		s, okS := argSlot(b[0])
		dims, okD := argIntSeq(b[1])
		inSym := symShapes[s]
		if !okS || !okD || len(dims) != len(inSym) {
			return nil, nil, false
		}
		out := make(symShape, len(inSym))
		for i, d := range dims {
			if d < 0 {
				d += int64(len(inSym))
			}
			if d < 0 || int(d) >= len(inSym) {
				return nil, nil, false
			}
			out[i] = inSym[d]
		}
		return remapped, []symShape{out}, true
	default:
		return nil, nil, false
	}
}

func widenAttentionOrKVOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape) (*pb.FunctionOp, []symShape, bool) {
	switch op.GetOp() {
	case "aten.index_copy_.default", "aten.index_copy.default":
		cSlot, okC := argAtSlot(op, 0)
		pSlot, okP := argAtSlot(op, 2)
		sSlot, okS := argAtSlot(op, 3)
		if !okC || !okP || !okS {
			return nil, nil, false
		}
		cSym, pSym, sSym := symShapes[cSlot], symShapes[pSlot], symShapes[sSlot]
		if cSym.hasDynamic() || len(cSym) != 4 || len(pSym) != 1 || pSym[0].kind != symM ||
			len(sSym) != 4 || sSym[2].kind != symM || sSym[0].kind != symConst || sSym[1].kind != symConst || sSym[3].kind != symConst {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(cSym)}, true
	case "aten.scaled_dot_product_attention.default":
		b, ok := bindOp(op, "aten.scaled_dot_product_attention.default", 0,
			"query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa")
		if !ok {
			return nil, nil, false
		}
		qSlot, okQ := argSlot(b[0])
		kSlot, okK := argSlot(b[1])
		vSlot, okV := argSlot(b[2])
		if !okQ || !okK || !okV {
			return nil, nil, false
		}
		qSym, kSym, vSym := symShapes[qSlot], symShapes[kSlot], symShapes[vSlot]
		if len(qSym) != 4 || qSym[2].kind != symM || kSym.hasDynamic() || vSym.hasDynamic() {
			return nil, nil, false
		}
		if maskSlot, okM := argSlot(b[3]); okM && !verifySDPAMaskSymShape(symShapes[maskSlot], qSym, kSym) {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(qSym)}, true
	case "vxpu.gqa_attention.default":
		qSlot, okQ := argAtSlot(op, 0)
		kSlot, okK := argAtSlot(op, 1)
		vSlot, okV := argAtSlot(op, 2)
		pSlot, okP := argAtSlot(op, 3)
		if !okQ || !okK || !okV || !okP {
			return nil, nil, false
		}
		qSym, kSym, vSym, pSym := symShapes[qSlot], symShapes[kSlot], symShapes[vSlot], symShapes[pSlot]
		if len(qSym) != 4 || qSym[2].kind != symM || kSym.hasDynamic() || vSym.hasDynamic() || len(pSym) != 1 || pSym[0].kind != symM {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(qSym)}, true
	case "vxpu.fused_add_rmsnorm.default":
		xSlot, okX := argAtSlot(op, 0)
		rSlot, okR := argAtSlot(op, 1)
		if !okX || !okR {
			return nil, nil, false
		}
		out, ok := broadcastSymShapes(symShapes[xSlot], symShapes[rSlot])
		if !ok || out[len(out)-1].kind != symConst {
			return nil, nil, false
		}
		return remapped, []symShape{out, slices.Clone(out)}, true
	default:
		return nil, nil, false
	}
}

func widenCSA2DecodeAttentionOp(
	op *pb.FunctionOp,
	slotMap map[uint32]uint32,
	symShapes map[uint32]symShape,
	origMeta []*pb.SlotMeta,
	batchSize, verifyWidth int64,
	emitStartPos func(mappedPos uint32, sliceDim int64, slicedShape []int64, dtype string) uint32,
) (*pb.FunctionOp, []symShape, bool) {
	remapped, ok := remapFunctionOp(op, slotMap)
	if !ok {
		return nil, nil, false
	}
	b, ok := bindOp(op, csa2DecodeAttentionWorkerOp, 0,
		"q", "k", "kv_norm_weight", "cos", "sin", "kv_cache", "cache_pos", "attn_sink", "scale", "window_size", "eps")
	if !ok {
		return nil, nil, false
	}
	syms, ok := argSymShapes(b, 8, symShapes)
	if !ok {
		return nil, nil, false
	}
	qSym, kSym, kwSym, cosSym, sinSym, kvSym, posSym, sinkSym := syms[0], syms[1], syms[2], syms[3], syms[4], syms[5], syms[6], syms[7]
	if len(qSym) != 4 || qSym[0] != (symDim{symConst, batchSize}) || qSym[1].kind != symM || qSym[2].kind != symConst || qSym[3].kind != symConst ||
		len(kSym) != 3 || kSym[0] != qSym[0] || kSym[1].kind != symM || kSym[2] != qSym[3] ||
		len(kwSym) != 1 || kwSym[0] != qSym[3] ||
		len(kvSym) != 3 || kvSym.hasDynamic() || kvSym[0] != qSym[0] || kvSym[1].val < verifyWidth || kvSym[2] != qSym[3] ||
		len(sinkSym) != 1 || sinkSym[0] != qSym[2] {
		return nil, nil, false
	}

	if !slices.Equal(cosSym, sinSym) || (len(cosSym) != 2 && len(cosSym) != 3) {
		return nil, nil, false
	}
	if len(cosSym) == 3 && (cosSym[0].kind != symConst || (cosSym[0].val != 1 && cosSym[0].val != batchSize)) {
		return nil, nil, false
	}
	halfRopeDim := cosSym[len(cosSym)-1]
	if halfRopeDim.kind != symConst || halfRopeDim.val <= 0 || 2*halfRopeDim.val > qSym[3].val {
		return nil, nil, false
	}
	seqDim := cosSym[len(cosSym)-2]
	// Pre-sliced cos and sin widen along the sequence dimension to S_q = verifyWidth.
	// Static RoPE tables stay strictly longer than verifyWidth so the kernel does
	// not misclassify them as pre-sliced.
	cosValid := seqDim.kind == symM || (seqDim.kind == symConst && seqDim.val > verifyWidth)
	if !cosValid {
		return nil, nil, false
	}

	var posSliceDim int64
	var posSlicedShape []int64
	switch {
	case len(posSym) == 1 && posSym[0].kind == symM:
		posSliceDim, posSlicedShape = 0, []int64{1}
	case len(posSym) == 2 && posSym[0] == (symDim{symConst, 1}) && posSym[1].kind == symM:
		posSliceDim, posSlicedShape = 1, []int64{1, 1}
	case len(posSym) == 2 && posSym[0].kind == symM && posSym[1] == (symDim{symConst, 1}):
		posSliceDim, posSlicedShape = 0, []int64{1, 1}
	default:
		return nil, nil, false
	}
	origPosSlot, ok := argSlot(b[6])
	if !ok {
		return nil, nil, false
	}
	mappedPosSlot, ok := slotMap[origPosSlot]
	if !ok {
		return nil, nil, false
	}
	startPosSlot := emitStartPos(mappedPosSlot, posSliceDim, posSlicedShape, origMeta[origPosSlot].GetDtype())
	if !setOpSlotArg(remapped, 6, "cache_pos", startPosSlot) {
		return nil, nil, false
	}
	return remapped, []symShape{slices.Clone(qSym)}, true
}

func verifySDPAMaskSymShape(maskSym, qSym, kSym symShape) bool {
	if len(maskSym) < 2 || len(maskSym) > 4 || len(kSym) != 4 {
		return false
	}
	if maskSym[len(maskSym)-2].kind != symM || maskSym[len(maskSym)-1] != kSym[2] {
		return false
	}
	offset := 4 - len(maskSym)
	for i := range len(maskSym) - 2 {
		d := maskSym[i]
		if d.kind != symConst || (d.val != 1 && d != qSym[i+offset]) {
			return false
		}
	}
	return true
}

func widenCumsumOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape) (*pb.FunctionOp, []symShape, bool) {
	b, ok := bindOp(op, "aten.cumsum.default", 0, "self", "dim", "dtype")
	if !ok {
		return nil, nil, false
	}
	s, okS := argSlot(b[0])
	if !okS {
		return nil, nil, false
	}
	inSym := symShapes[s]
	dim, okD := argNormDim(b[1], len(inSym))
	if !okD || inSym[dim].kind != symConst {
		return nil, nil, false
	}
	return remapped, []symShape{slices.Clone(inSym)}, true
}

func widenConstantPadNdOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, outMeta *pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	b, ok := bindOp(op, "aten.constant_pad_nd.default", 0, "self", "pad", "value")
	if !ok {
		return nil, nil, false
	}
	s, okS := argSlot(b[0])
	pad, okP := argIntSeq(b[1])
	if !okS || !okP || len(pad)%2 != 0 {
		return nil, nil, false
	}
	inSym := symShapes[s]
	numPadDims := len(pad) / 2
	if numPadDims > len(inSym) || len(outMeta.GetShape()) != len(inSym) {
		return nil, nil, false
	}
	out := slices.Clone(inSym)
	for i := range numPadDims {
		padLeft, padRight := pad[2*i], pad[2*i+1]
		if padLeft == 0 && padRight == 0 {
			continue
		}
		d := len(inSym) - 1 - i
		if inSym[d].kind != symConst {
			return nil, nil, false
		}
		newSize := inSym[d].val + padLeft + padRight
		if newSize < 0 || newSize != outMeta.GetShape()[d] {
			return nil, nil, false
		}
		out[d] = symDim{kind: symConst, val: newSize}
	}
	return remapped, []symShape{out}, true
}

func widenIndexOp(
	op, remapped *pb.FunctionOp,
	symShapes map[uint32]symShape,
	origMeta []*pb.SlotMeta,
	outMeta *pb.SlotMeta,
	batchSize int64,
) (*pb.FunctionOp, []symShape, bool) {
	var selfSlot, idxSlot uint32
	idxDim := -1
	require1DIdx := false
	switch op.GetOp() {
	case "aten.index.Tensor":
		b, ok := bindOp(op, "aten.index.Tensor", 0, "self", "indices")
		if !ok {
			return nil, nil, false
		}
		var okS bool
		if selfSlot, okS = argSlot(b[0]); !okS {
			return nil, nil, false
		}
		sv, okSeq := b[1].GetKind().(*pb.OpArg_SequenceVal)
		if !okSeq {
			return nil, nil, false
		}
		items := sv.SequenceVal.GetItems()
		if len(items) == 0 || len(items) > len(symShapes[selfSlot]) {
			return nil, nil, false
		}
		for i, it := range items {
			if isNoneArg(it) {
				continue
			}
			s, okI := argSlot(it)
			if !okI || idxDim >= 0 {
				return nil, nil, false
			}
			idxDim, idxSlot = i, s
		}
	case "aten.index_select.default":
		b, ok := bindOp(op, "aten.index_select.default", 0, "self", "dim", "index")
		if !ok {
			return nil, nil, false
		}
		var okS, okI, okD bool
		if selfSlot, okS = argSlot(b[0]); !okS {
			return nil, nil, false
		}
		if idxSlot, okI = argSlot(b[2]); !okI {
			return nil, nil, false
		}
		if idxDim, okD = argNormDim(b[1], len(symShapes[selfSlot])); !okD {
			return nil, nil, false
		}
		require1DIdx = true
	default:
		return nil, nil, false
	}

	selfSym, idxSym := symShapes[selfSlot], symShapes[idxSlot]
	if idxDim < 0 || selfSym[idxDim].kind != symConst || (require1DIdx && len(idxSym) != 1) ||
		int(idxSlot) >= len(origMeta) || origMeta[idxSlot] == nil || !isIntDtype(origMeta[idxSlot].GetDtype()) ||
		(selfSym.hasDynamic() && idxSym.hasDynamic()) {
		return nil, nil, false
	}
	out := make(symShape, 0, len(selfSym)-1+len(idxSym))
	out = append(out, selfSym[:idxDim]...)
	out = append(out, idxSym...)
	out = append(out, selfSym[idxDim+1:]...)
	if !slices.Equal(out.concrete(batchSize, 1), outMeta.GetShape()) {
		return nil, nil, false
	}
	return remapped, []symShape{out}, true
}

func broadcastSymShapes(a, b symShape) (symShape, bool) {
	n := max(len(a), len(b))
	out := make(symShape, n)
	for i := range n {
		ia, ib := len(a)-1-i, len(b)-1-i
		var d symDim
		switch {
		case ia < 0:
			d = b[ib]
		case ib < 0:
			d = a[ia]
		case a[ia] == b[ib]:
			d = a[ia]
		case a[ia].kind == symConst && a[ia].val == 1:
			d = b[ib]
		case b[ib].kind == symConst && b[ib].val == 1:
			d = a[ia]
		default:
			return nil, false
		}
		out[n-1-i] = d
	}
	return out, true
}

func widenReductionOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape) (*pb.FunctionOp, []symShape, bool) {
	if len(op.GetArgs()) < 2 {
		return nil, nil, false
	}
	s, okS := argSlot(op.GetArgs()[0])
	if !okS {
		return nil, nil, false
	}
	inSym := symShapes[s]
	dims, okD := argIntSeq(op.GetArgs()[1])
	if !okD {
		single, okSingle := argInt(op.GetArgs()[1])
		if !okSingle {
			return nil, nil, false
		}
		dims = []int64{single}
	}
	// Empty dim=[] in ATen reduces across every dimension including M / B*M.
	if len(dims) == 0 {
		return nil, nil, false
	}
	keepdim, ok := extractKeepdim(op)
	if !ok {
		return nil, nil, false
	}
	reduced := make(map[int]bool, len(dims))
	for _, d := range dims {
		if d < 0 {
			d += int64(len(inSym))
		}
		if d < 0 || int(d) >= len(inSym) || inSym[d].kind != symConst {
			return nil, nil, false
		}
		reduced[int(d)] = true
	}
	out := make(symShape, 0, len(inSym))
	for i, dim := range inSym {
		if reduced[i] {
			if keepdim {
				out = append(out, symDim{kind: symConst, val: 1})
			}
			continue
		}
		out = append(out, dim)
	}
	return remapped, []symShape{out}, true
}

func extractKeepdim(op *pb.FunctionOp) (bool, bool) {
	keepdim := false
	if len(op.GetArgs()) >= 3 && !isNoneArg(op.GetArgs()[2]) {
		kd, ok := argBool(op.GetArgs()[2])
		if !ok {
			return false, false
		}
		keepdim = kd
	}
	for _, kw := range op.GetKwargs() {
		if kw.GetName() == "keepdim" {
			kd, ok := argBool(kw.GetValue())
			if !ok {
				return false, false
			}
			keepdim = kd
		}
	}
	return keepdim, true
}

func widenCatOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, outMeta *pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	b, ok := bindOp(op, "aten.cat.default", 0, "tensors", "dim")
	if !ok {
		return nil, nil, false
	}
	seq := b[0].GetSequenceVal().GetItems()
	if len(seq) == 0 {
		return nil, nil, false
	}
	firstSlot, ok0 := argSlot(seq[0])
	if !ok0 {
		return nil, nil, false
	}
	baseSym := symShapes[firstSlot]
	dim := 0
	if b[1] != nil && !isNoneArg(b[1]) {
		d, okD := argNormDim(b[1], len(baseSym))
		if !okD {
			return nil, nil, false
		}
		dim = d
	}
	if baseSym[dim].kind != symConst {
		return nil, nil, false
	}
	for _, item := range seq[1:] {
		s, okS := argSlot(item)
		if !okS {
			return nil, nil, false
		}
		cur := symShapes[s]
		if len(cur) != len(baseSym) || cur[dim].kind != symConst {
			return nil, nil, false
		}
		for i := range baseSym {
			if i != dim && cur[i] != baseSym[i] {
				return nil, nil, false
			}
		}
	}
	out := slices.Clone(baseSym)
	out[dim] = symDim{kind: symConst, val: outMeta.GetShape()[dim]}
	return remapped, []symShape{out}, true
}

func widenSplitOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, origOutMetas []*pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	s, okS := argAtSlot(op, 0)
	if !okS || len(op.GetArgs()) < 2 {
		return nil, nil, false
	}
	inSym := symShapes[s]
	dim := 0
	if len(op.GetArgs()) >= 3 && !isNoneArg(op.GetArgs()[2]) {
		d, okD := argNormDim(op.GetArgs()[2], len(inSym))
		if !okD {
			return nil, nil, false
		}
		dim = d
	}
	for _, kw := range op.GetKwargs() {
		if kw.GetName() == "dim" {
			d, okD := argNormDim(kw.GetValue(), len(inSym))
			if !okD {
				return nil, nil, false
			}
			dim = d
		}
	}
	if inSym[dim].kind != symConst {
		return nil, nil, false
	}
	outs := make([]symShape, len(origOutMetas))
	for i, m := range origOutMetas {
		cur := slices.Clone(inSym)
		cur[dim] = symDim{kind: symConst, val: m.GetShape()[dim]}
		outs[i] = cur
	}
	return remapped, outs, true
}

func widenSliceOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, outMeta *pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	s, okS := argAtSlot(op, 0)
	if !okS {
		return nil, nil, false
	}
	inSym := symShapes[s]
	dim := 0
	if len(op.GetArgs()) >= 2 && !isNoneArg(op.GetArgs()[1]) {
		d, okD := argNormDim(op.GetArgs()[1], len(inSym))
		if !okD {
			return nil, nil, false
		}
		dim = d
	}
	if inSym[dim].kind != symConst {
		return nil, nil, false
	}
	out := slices.Clone(inSym)
	out[dim] = symDim{kind: symConst, val: outMeta.GetShape()[dim]}
	return remapped, []symShape{out}, true
}

func widenViewOp(
	op, remapped *pb.FunctionOp,
	symShapes map[uint32]symShape,
	outMeta *pb.SlotMeta,
	batchSize, verifyWidth int64,
) (*pb.FunctionOp, []symShape, bool) {
	sizeParam := "size"
	if op.GetOp() == "aten.reshape.default" {
		sizeParam = "shape"
	}
	b, ok := bindOp(op, op.GetOp(), 0, "self", sizeParam)
	if !ok && sizeParam == "shape" {
		b, ok = bindOp(op, op.GetOp(), 0, "self", "size")
	}
	if !ok {
		return nil, nil, false
	}
	s, okS := argSlot(b[0])
	if !okS {
		return nil, nil, false
	}
	inSym := symShapes[s]
	outConcrete := outMeta.GetShape()
	if !inSym.hasDynamic() {
		return remapped, []symShape{constSymShape(outConcrete)}, true
	}
	outSym := inferWidenedViewShape(inSym, outConcrete, batchSize)
	if outSym == nil || !setSizeArg(remapped, outSym.concrete(batchSize, verifyWidth)) {
		return nil, nil, false
	}
	if remapped.Op == "aten.view.default" || remapped.Op == "aten._unsafe_view.default" {
		remapped.Op = "aten.reshape.default"
		for _, kw := range remapped.Kwargs {
			if kw.GetName() == "size" {
				kw.Name = "shape"
			}
		}
	}
	return remapped, []symShape{outSym}, true
}

func inferWidenedViewShape(inSym symShape, outConcrete []int64, batchSize int64) symShape {
	constProd := func(dims symShape) (int64, bool) {
		p := int64(1)
		for _, d := range dims {
			if d.kind != symConst {
				return 0, false
			}
			p *= d.val
		}
		return p, true
	}
	intProd := func(dims []int64) int64 {
		p := int64(1)
		for _, d := range dims {
			p *= d
		}
		return p
	}
	// Preserve 1D [M] when a single-token [1] view is a no-op.
	if len(inSym) == 1 && inSym[0].kind == symM && len(outConcrete) == 1 && outConcrete[0] == 1 {
		return symShape{{symM, 1}}
	}
	// Flatten [B, M, rest...] -> [B*M, prod(rest)] before mm/addmm.
	if len(inSym) >= 3 && inSym[0] == (symDim{symConst, batchSize}) && inSym[1].kind == symM &&
		len(outConcrete) == 2 && outConcrete[0] == batchSize {
		if restProd, ok := constProd(inSym[2:]); ok && restProd == outConcrete[1] {
			return symShape{{symBM, batchSize}, {symConst, restProd}}
		}
	}
	// Unflatten [B*M, Out] -> [B, M, rest...] after mm/addmm.
	if len(inSym) == 2 && inSym[0] == (symDim{symBM, batchSize}) && inSym[1].kind == symConst &&
		len(outConcrete) >= 3 && outConcrete[0] == batchSize && outConcrete[1] == 1 &&
		intProd(outConcrete[2:]) == inSym[1].val {
		out := make(symShape, 0, len(outConcrete))
		out = append(out, symDim{symConst, batchSize}, symDim{symM, 1})
		for _, d := range outConcrete[2:] {
			out = append(out, symDim{symConst, d})
		}
		return out
	}
	// Flatten MoE expert-expanded dims [B*M, k, D] -> [(B*k)*M, D] and [B*M, k] -> [(B*k)*M, 1].
	if len(inSym) == 3 && inSym[0].kind == symBM && inSym[1].kind == symConst && inSym[2].kind == symConst &&
		len(outConcrete) == 2 && outConcrete[0] == inSym[0].val*inSym[1].val && outConcrete[1] == inSym[2].val {
		return symShape{{symBM, outConcrete[0]}, {symConst, outConcrete[1]}}
	}
	if len(inSym) == 2 && inSym[0].kind == symBM && inSym[1].kind == symConst &&
		len(outConcrete) == 2 && outConcrete[0] == inSym[0].val*inSym[1].val && outConcrete[1] == 1 {
		return symShape{{symBM, outConcrete[0]}, {symConst, 1}}
	}
	// Unflatten MoE expert-expanded dims [(B*k)*M, D] -> [B*M, k, D] with k > 1.
	if len(inSym) == 2 && inSym[0].kind == symBM && inSym[1].kind == symConst &&
		len(outConcrete) == 3 && outConcrete[0] == batchSize && outConcrete[1] > 1 &&
		batchSize*outConcrete[1] == inSym[0].val && outConcrete[2] == inSym[1].val {
		return symShape{{symBM, batchSize}, {symConst, outConcrete[1]}, {symConst, outConcrete[2]}}
	}
	// Split/merge trailing head dims while preserving [B, M, ...].
	if len(inSym) >= 3 && inSym[0] == (symDim{symConst, batchSize}) && inSym[1].kind == symM &&
		len(outConcrete) >= 3 && outConcrete[0] == batchSize && outConcrete[1] == 1 {
		if inProd, ok := constProd(inSym[2:]); ok && inProd == intProd(outConcrete[2:]) {
			out := make(symShape, 0, len(outConcrete))
			out = append(out, symDim{symConst, batchSize}, symDim{symM, 1})
			for _, d := range outConcrete[2:] {
				out = append(out, symDim{symConst, d})
			}
			return out
		}
	}
	// Preserve a leading constant group dimension ([G, B, M, ...] <-> [G, B*M, ...]).
	if len(inSym) >= 3 && len(outConcrete) >= 3 &&
		inSym[0].kind == symConst && inSym[0].val == outConcrete[0] &&
		inSym[1].kind != symM {
		if rest := inferWidenedViewShape(inSym[1:], outConcrete[1:], batchSize); rest != nil {
			return append(symShape{inSym[0]}, rest...)
		}
	}
	return nil
}

func widenExpandOp(
	op, remapped *pb.FunctionOp,
	symShapes map[uint32]symShape,
	outMeta *pb.SlotMeta,
	verifyWidth int64,
) (*pb.FunctionOp, []symShape, bool) {
	b, ok := bindOp(op, "aten.expand.default", 0, "self", "size", "implicit")
	if !ok {
		return nil, nil, false
	}
	s, okS := argSlot(b[0])
	target, okT := argIntSeq(b[1])
	if !okS || !okT {
		return nil, nil, false
	}
	inSym := symShapes[s]
	outConcrete := outMeta.GetShape()
	if len(target) != len(outConcrete) || len(inSym) > len(target) {
		return nil, nil, false
	}
	pad := len(target) - len(inSym)
	outSym := make(symShape, len(target))
	newTarget := slices.Clone(target)
	for i := range target {
		if i < pad {
			outSym[i] = symDim{kind: symConst, val: outConcrete[i]}
			continue
		}
		d := inSym[i-pad]
		switch d.kind {
		case symM:
			if target[i] != 1 && target[i] != -1 {
				return nil, nil, false
			}
			if target[i] == 1 {
				newTarget[i] = verifyWidth
			}
			outSym[i] = d
		case symBM:
			return nil, nil, false
		default:
			outSym[i] = symDim{kind: symConst, val: outConcrete[i]}
		}
	}
	if !setSizeArg(remapped, newTarget) {
		return nil, nil, false
	}
	return remapped, []symShape{outSym}, true
}

func setSizeArg(op *pb.FunctionOp, newShape []int64) bool {
	if len(op.Args) >= 2 {
		op.Args[1] = intSeqOpArg(newShape)
		return true
	}
	for _, kw := range op.Kwargs {
		if kw.GetName() == "size" || kw.GetName() == "shape" {
			kw.Value = intSeqOpArg(newShape)
			return true
		}
	}
	return false
}

func argIntSeq(a *pb.OpArg) ([]int64, bool) {
	if a == nil {
		return nil, false
	}
	sv, ok := a.GetKind().(*pb.OpArg_SequenceVal)
	if !ok {
		return nil, false
	}
	items := sv.SequenceVal.GetItems()
	out := make([]int64, len(items))
	for i, it := range items {
		v, okV := argInt(it)
		if !okV {
			return nil, false
		}
		out[i] = v
	}
	return out, true
}

func intSeqOpArg(vals []int64) *pb.OpArg {
	items := make([]*pb.OpArg, len(vals))
	for i, v := range vals {
		items[i] = &pb.OpArg{Kind: &pb.OpArg_IntVal{IntVal: v}}
	}
	return &pb.OpArg{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: items}}}
}

func remapFunctionOp(op *pb.FunctionOp, slotMap map[uint32]uint32) (*pb.FunctionOp, bool) {
	out := proto.CloneOf(op)
	for i, a := range out.Args {
		mapped, ok := remapOpArg(a, slotMap)
		if !ok {
			return nil, false
		}
		out.Args[i] = mapped
	}
	for _, kw := range out.Kwargs {
		mapped, ok := remapOpArg(kw.Value, slotMap)
		if !ok {
			return nil, false
		}
		kw.Value = mapped
	}
	return out, true
}

func remapOpArg(a *pb.OpArg, slotMap map[uint32]uint32) (*pb.OpArg, bool) {
	if a == nil {
		return nil, true
	}
	switch k := a.GetKind().(type) {
	case *pb.OpArg_ValueSlot:
		mapped, ok := slotMap[k.ValueSlot]
		if !ok {
			return nil, false
		}
		return opSlotArg(mapped), true
	case *pb.OpArg_SequenceVal:
		items := make([]*pb.OpArg, len(k.SequenceVal.GetItems()))
		for i, it := range k.SequenceVal.GetItems() {
			mapped, ok := remapOpArg(it, slotMap)
			if !ok {
				return nil, false
			}
			items[i] = mapped
		}
		return &pb.OpArg{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{
			Items:   items,
			IsTuple: k.SequenceVal.GetIsTuple(),
		}}}, true
	}
	return a, true
}
