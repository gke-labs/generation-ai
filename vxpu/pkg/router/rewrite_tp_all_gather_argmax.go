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

const tpAllGatherArgmaxRuleName = "tp_all_gather_argmax"

var tpArgmaxDtypes = map[string]bool{
	"bfloat16": true, "float16": true, "float32": true, "float64": true,
	"int8": true, "uint8": true, "int16": true, "int32": true, "int64": true,
}

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:    tpAllGatherArgmaxRuleName,
		devices: []string{"cuda", "tpu"},
		opNames: []string{"aten.argmax.default"},
		pureOps: []string{TPAllGatherOp},
		match:   matchTPAllGatherArgmax,
	})
}

type tpArgmaxStep struct {
	// node is the intervening pure SSA node between tp_all_gather and argmax.
	node *ssaNode
	// reshape reports whether node reshapes leading dimensions while keeping the last dimension fixed.
	reshape bool
	// skip reports whether node is an identity or widening cast omitted on local logits.
	skip bool
	// outMeta is the output SlotMeta of node in the original graph.
	outMeta *pb.SlotMeta
}

// matchTPAllGatherArgmax rewrites aten.argmax.default over the last dimension
// of a single-use vxpu.tp_all_gather.default into local aten.max.dim per rank,
// scalar-width all-gathers of local max values and indices, and exact
// lowest-index tie-breaking global index recovery.
func matchTPAllGatherArgmax(g *ssaGraph, argmax *ssaNode) *ssaRewrite {
	args, ok := bindOp(argmax.op, "aten.argmax.default", 0, "self", "dim", "keepdim")
	if !ok || args[1] == nil || isNoneArg(args[1]) {
		return nil
	}
	inSlot, ok := argSlot(args[0])
	if !ok {
		return nil
	}
	inMeta, outMeta := g.meta(inSlot), g.meta(argmax.outputs[0])
	if !validSlotMetaMin(inMeta, 1) || !validSlotMetaMin(outMeta, 0) || outMeta.GetDtype() != "int64" {
		return nil
	}
	inShape := inMeta.GetShape()
	if !isLastDimArg(args[1], len(inShape)) {
		return nil
	}
	keepdim := false
	if args[2] != nil && !isNoneArg(args[2]) {
		if keepdim, ok = argBool(args[2]); !ok {
			return nil
		}
	}
	outLead := inShape[:len(inShape)-1]
	if keepdim {
		if !shapeLeadingMatch(outMeta.GetShape(), inShape, 1) {
			return nil
		}
	} else if !slices.Equal(outMeta.GetShape(), outLead) {
		return nil
	}
	fullSize := inShape[len(inShape)-1]
	localSlot, localMeta, shardSize, worldSize, steps, matched, ok := traceTPAllGatherArgmax(g, argmax, inSlot, fullSize)
	if !ok {
		return nil
	}

	rw := g.newRewrite(argmax, append([]*ssaNode{argmax}, matched...)...)
	localDtype := localMeta.GetDtype()
	curLocal, curShape := localSlot, slices.Clone(localMeta.GetShape())
	for i := len(steps) - 1; i >= 0; i-- {
		st := steps[i]
		if st.skip {
			continue
		}
		nextShape := slices.Clone(st.outMeta.GetShape())
		nextShape[len(nextShape)-1] = shardSize
		if st.reshape && slices.Equal(curShape, nextShape) {
			continue
		}
		var op *pb.FunctionOp
		if st.reshape {
			op = &pb.FunctionOp{
				Op:           "aten.reshape.default",
				Args:         []*pb.OpArg{opSlotArg(curLocal), intSeqOpArg(nextShape)},
				ProvenanceId: st.node.op.GetProvenanceId(),
			}
		} else {
			op = proto.CloneOf(st.node.op)
			visitOpValueSlots(op, func(s *uint32) bool { *s = curLocal; return true })
		}
		curLocal = rw.emit(op, &pb.SlotMeta{Dtype: localDtype, Shape: nextShape})[0]
		curShape = nextShape
	}
	if len(curShape) != len(outLead)+1 || !slices.Equal(curShape[:len(outLead)], outLead) || curShape[len(outLead)] != shardSize {
		return nil
	}

	prov := argmax.op.GetProvenanceId()
	keepShape := append(slices.Clone(outLead), 1)
	gatherShape := append(slices.Clone(outLead), worldSize)
	maxOuts := rw.emit(&pb.FunctionOp{
		Op: "aten.max.dim", Args: []*pb.OpArg{opSlotArg(curLocal), intOpArg(-1), boolOpArg(true)},
		UnpackOutputs: 2, ProvenanceId: prov,
	},
		&pb.SlotMeta{Dtype: localDtype, Shape: slices.Clone(keepShape)},
		&pb.SlotMeta{Dtype: "int64", Shape: slices.Clone(keepShape)},
	)
	gVals := rw.emit(&pb.FunctionOp{
		Op: TPAllGatherOp, Args: []*pb.OpArg{opSlotArg(maxOuts[0]), intOpArg(-1)}, ProvenanceId: prov,
	}, &pb.SlotMeta{Dtype: localDtype, Shape: slices.Clone(gatherShape)})[0]
	gIdx := rw.emit(&pb.FunctionOp{
		Op: TPAllGatherOp, Args: []*pb.OpArg{opSlotArg(maxOuts[1]), intOpArg(-1)}, ProvenanceId: prov,
	}, &pb.SlotMeta{Dtype: "int64", Shape: slices.Clone(gatherShape)})[0]
	bestRank := rw.emit(&pb.FunctionOp{
		Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(gVals), intOpArg(-1), boolOpArg(true)}, ProvenanceId: prov,
	}, &pb.SlotMeta{Dtype: "int64", Shape: slices.Clone(keepShape)})[0]
	winLocal := rw.emit(&pb.FunctionOp{
		Op: "aten.gather.default", Args: []*pb.OpArg{opSlotArg(gIdx), intOpArg(-1), opSlotArg(bestRank)}, ProvenanceId: prov,
	}, &pb.SlotMeta{Dtype: "int64", Shape: slices.Clone(keepShape)})[0]
	rankOff := rw.emit(&pb.FunctionOp{
		Op: "aten.mul.Scalar", Args: []*pb.OpArg{opSlotArg(bestRank), intOpArg(shardSize)}, ProvenanceId: prov,
	}, &pb.SlotMeta{Dtype: "int64", Shape: slices.Clone(keepShape)})[0]
	result := rw.emit(&pb.FunctionOp{
		Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(rankOff), opSlotArg(winLocal)}, ProvenanceId: prov,
	}, &pb.SlotMeta{Dtype: "int64", Shape: slices.Clone(keepShape)})[0]
	if !keepdim {
		result = rw.emit(&pb.FunctionOp{
			Op: "aten.squeeze.dim", Args: []*pb.OpArg{opSlotArg(result), intOpArg(-1)}, ProvenanceId: prov,
		}, &pb.SlotMeta{Dtype: "int64", Shape: slices.Clone(outLead)})[0]
	}
	rw.replaceSlot(argmax.outputs[0], result)
	return rw
}

func traceTPAllGatherArgmax(
	g *ssaGraph, argmax *ssaNode, startSlot uint32, fullSize int64,
) (uint32, *pb.SlotMeta, int64, int64, []tpArgmaxStep, []*ssaNode, bool) {
	var steps []tpArgmaxStep
	var matched []*ssaNode
	cur := startSlot
	for range maxFusionArgDepth {
		if !slotPrivate(g, cur) {
			return 0, nil, 0, 0, nil, nil, false
		}
		p := g.producer(cur)
		if p == nil || !p.pure || p.barrierEpoch != argmax.barrierEpoch || len(p.outputs) != 1 {
			return 0, nil, 0, 0, nil, nil, false
		}
		matched = append(matched, p)
		if p.op.GetOp() == TPAllGatherOp {
			agArgs, ok := bindOp(p.op, TPAllGatherOp, 0, "x", "dim")
			if !ok {
				return 0, nil, 0, 0, nil, nil, false
			}
			localSlot, ok := argSlot(agArgs[0])
			if !ok {
				return 0, nil, 0, 0, nil, nil, false
			}
			localMeta, agMeta := g.meta(localSlot), g.meta(p.outputs[0])
			if !validSlotMetaMin(localMeta, 1) || !validSlotMetaMin(agMeta, 1) ||
				!tpArgmaxDtypes[localMeta.GetDtype()] || localMeta.GetDtype() != agMeta.GetDtype() {
				return 0, nil, 0, 0, nil, nil, false
			}
			localShape, agShape := localMeta.GetShape(), agMeta.GetShape()
			if agArgs[1] != nil && !isNoneArg(agArgs[1]) && !isLastDimArg(agArgs[1], len(agShape)) {
				return 0, nil, 0, 0, nil, nil, false
			}
			r := len(agShape)
			if len(localShape) != r || !slices.Equal(localShape[:r-1], agShape[:r-1]) {
				return 0, nil, 0, 0, nil, nil, false
			}
			// Require shardSize > 1 so the emitted 1-element-per-rank gathers
			// do not re-trigger this rule and the rewrite strictly reduces gather volume.
			shardSize := localShape[r-1]
			if shardSize <= 1 || agShape[r-1] != fullSize || fullSize <= shardSize || fullSize%shardSize != 0 {
				return 0, nil, 0, 0, nil, nil, false
			}
			return localSlot, localMeta, shardSize, fullSize / shardSize, steps, matched, true
		}
		next, step, ok := matchTPArgmaxStep(g, p, fullSize)
		if !ok {
			return 0, nil, 0, 0, nil, nil, false
		}
		steps = append(steps, step)
		cur = next
	}
	return 0, nil, 0, 0, nil, nil, false
}

func matchTPArgmaxStep(g *ssaGraph, n *ssaNode, fullSize int64) (uint32, tpArgmaxStep, bool) {
	if n.op.GetUnpackOutputs() != 0 || len(n.inputs) != 1 {
		return 0, tpArgmaxStep{}, false
	}
	src, ok := firstSlotArg(n.op)
	if !ok || src != n.inputs[0] {
		return 0, tpArgmaxStep{}, false
	}
	slotRefs := 0
	visitOpValueSlots(n.op, func(*uint32) bool { slotRefs++; return true })
	inMeta, outMeta := g.meta(src), g.meta(n.outputs[0])
	if slotRefs != 1 || !validSlotMetaMin(inMeta, 1) || !validSlotMetaMin(outMeta, 1) {
		return 0, tpArgmaxStep{}, false
	}
	inShape, outShape := inMeta.GetShape(), outMeta.GetShape()
	if inShape[len(inShape)-1] != fullSize || outShape[len(outShape)-1] != fullSize {
		return 0, tpArgmaxStep{}, false
	}
	switch opName := n.op.GetOp(); opName {
	case "aten.alias.default", "aten.detach.default", "aten.clone.default", "aten.contiguous.default":
		if sameValidShape(inMeta, outMeta, true) {
			return src, tpArgmaxStep{node: n, skip: true, outMeta: outMeta}, true
		}
	case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default":
		if len(n.op.GetArgs()) == 2 && len(n.op.GetKwargs()) == 0 && isIntSeqArg(n.op.GetArgs()[1]) &&
			inMeta.GetDtype() == outMeta.GetDtype() {
			inLead, ok1 := shapeNumel(inShape[:len(inShape)-1])
			outLead, ok2 := shapeNumel(outShape[:len(outShape)-1])
			if ok1 && ok2 && inLead == outLead {
				return src, tpArgmaxStep{node: n, reshape: true, outMeta: outMeta}, true
			}
		}
	case "aten.select.int":
		b, ok := bindOp(n.op, opName, 0, "self", "dim", "index")
		if ok && inMeta.GetDtype() == outMeta.GetDtype() && len(inShape) >= 2 {
			if d, okD := argNormDim(b[1], len(inShape)); okD && d < len(inShape)-1 {
				if _, okI := argInt(b[2]); okI {
					return src, tpArgmaxStep{node: n, outMeta: outMeta}, true
				}
			}
		}
	case "aten.slice.Tensor":
		b, ok := bindOp(n.op, opName, 0, "self", "dim", "start", "end", "step")
		if ok && inMeta.GetDtype() == outMeta.GetDtype() && len(inShape) >= 2 {
			d, okD := 0, true
			if b[1] != nil && !isNoneArg(b[1]) {
				d, okD = argNormDim(b[1], len(inShape))
			}
			if okD && d < len(inShape)-1 {
				return src, tpArgmaxStep{node: n, outMeta: outMeta}, true
			}
		}
	case "aten.unsqueeze.default":
		b, ok := bindOp(n.op, opName, 0, "self", "dim")
		if ok && inMeta.GetDtype() == outMeta.GetDtype() {
			if d, okD := argNormDim(b[1], len(outShape)); okD && d < len(outShape)-1 {
				return src, tpArgmaxStep{node: n, outMeta: outMeta}, true
			}
		}
	case "aten.squeeze.dim":
		b, ok := bindOp(n.op, opName, 0, "self", "dim")
		if ok && inMeta.GetDtype() == outMeta.GetDtype() && len(inShape) >= 2 {
			if d, okD := argNormDim(b[1], len(inShape)); okD && d < len(inShape)-1 {
				return src, tpArgmaxStep{node: n, outMeta: outMeta}, true
			}
		}
	}
	if castSrc, ok := parsePureCast(n.op); ok && castSrc == src && sameValidShape(inMeta, outMeta, false) &&
		fusedAddRMSNormDtypes[inMeta.GetDtype()] && isSameOrWideningFPDtype(inMeta.GetDtype(), outMeta.GetDtype()) {
		return src, tpArgmaxStep{node: n, skip: true, outMeta: outMeta}, true
	}
	return 0, tpArgmaxStep{}, false
}

func boolOpArg(v bool) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_BoolVal{BoolVal: v}} }
