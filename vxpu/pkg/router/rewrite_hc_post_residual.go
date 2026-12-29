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

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	hcPostResidualRuleName  = "hc_post_residual"
	hcPostResidualCatalogOp = "vxpu::hc_post_residual"
	hcPostResidualWorkerOp  = "vxpu.hc_post_residual.default"
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:      hcPostResidualRuleName,
		catalogOp: hcPostResidualCatalogOp,
		opNames:   []string{"aten.add.Tensor"},
		pureOps:   []string{hcPostResidualWorkerOp},
		match:     matchHCPostResidual,
	})
}

func matchHCPostResidual(g *ssaGraph, add *ssaNode) *ssaRewrite {
	aSlot, bSlot, ok := matchResidualAdd(add.op)
	addMeta := g.meta(add.outputs[0])
	if !ok || !validSlotMetaMin(addMeta, 2) || addMeta.GetDtype() != "float32" {
		return nil
	}
	resShape := addMeta.GetShape()
	rank := len(resShape)
	hc, hiddenSize := resShape[rank-2], resShape[rank-1]
	if hc <= 0 || hc > hcFusedMaxMult || hiddenSize <= 0 {
		return nil
	}
	lead := resShape[:rank-2]
	yShape := append(slices.Clone(lead), hiddenSize)
	postShape := append(slices.Clone(lead), hc)
	combShape := append(slices.Clone(lead), hc, hc)
	combMulShape := append(slices.Clone(lead), hc, hc, hiddenSize)

	for _, pair := range [2][2]uint32{{aSlot, bSlot}, {bSlot, aSlot}} {
		resSlot, combSlot, combNodes, okComb := matchHCCombSum(g, pair[1], add, resShape, combMulShape, combShape)
		if !okComb {
			continue
		}
		ySlot, postSlot, postNodes, okPost := matchHCPostMul(g, pair[0], add, resShape, yShape, postShape)
		if !okPost {
			continue
		}
		outNode, tailNodes, okOut := matchHCTerminalCast(g, add, resShape, g.meta(resSlot).GetDtype())
		if !okOut {
			continue
		}
		matched := slices.Concat(tailNodes, postNodes, combNodes)
		if hasInternalInput(g, matched, ySlot, resSlot, postSlot, combSlot) {
			continue
		}
		outSlot := outNode.outputs[0]
		rw := g.newRewrite(outNode, matched...)
		outs := rw.emit(&pb.FunctionOp{
			Op: hcPostResidualWorkerOp,
			Args: []*pb.OpArg{
				opSlotArg(ySlot), opSlotArg(resSlot), opSlotArg(postSlot), opSlotArg(combSlot),
			},
			ProvenanceId: firstProvenance(outNode, add),
		}, g.meta(outSlot))
		rw.replaceSlot(outSlot, outs[0])
		return rw
	}
	return nil
}

func matchHCCombSum(g *ssaGraph, termSlot uint32, add *ssaNode, resShape, combMulShape, combShape []int64) (uint32, uint32, []*ssaNode, bool) {
	sumNode, sumAl, ok := resolvePrivateOp(g, termSlot, add, resShape, "float32")
	if !ok {
		return 0, 0, nil, false
	}
	rank := len(resShape)
	mulSlot, ok := parseHCSumReduce(sumNode.op, rank+1, rank-2)
	if !ok {
		return 0, 0, nil, false
	}
	mulNode, mulAl, ok := resolvePrivateOp(g, mulSlot, add, combMulShape, "float32")
	if !ok {
		return 0, 0, nil, false
	}
	m0, m1, ok := matchBinaryOp(mulNode.op, "aten.mul.Tensor")
	if !ok {
		return 0, 0, nil, false
	}
	combUnsqShape := append(slices.Clone(combShape), 1)
	resUnsqShape := append(slices.Clone(resShape[:rank-1]), 1, resShape[rank-1])
	for _, pair := range [2][2]uint32{{m0, m1}, {m1, m0}} {
		combSlot, combNodes, okComb := peelHCUnsqueeze(g, pair[0], add, combMulShape, combUnsqShape, combShape, rank)
		if !okComb {
			continue
		}
		resSlot, resNodes, okRes := peelHCUnsqueeze(g, pair[1], add, combMulShape, resUnsqShape, resShape, rank-1)
		if okRes {
			return resSlot, combSlot, slices.Concat([]*ssaNode{sumNode, mulNode}, sumAl, mulAl, combNodes, resNodes), true
		}
	}
	return 0, 0, nil, false
}

func matchHCPostMul(g *ssaGraph, termSlot uint32, add *ssaNode, resShape, yShape, postShape []int64) (uint32, uint32, []*ssaNode, bool) {
	mulNode, mulAl, ok := resolvePrivateOp(g, termSlot, add, resShape, "float32")
	if !ok {
		return 0, 0, nil, false
	}
	m0, m1, ok := matchBinaryOp(mulNode.op, "aten.mul.Tensor")
	if !ok {
		return 0, 0, nil, false
	}
	rank := len(resShape)
	postUnsqShape := append(slices.Clone(postShape), 1)
	yUnsqShape := append(slices.Clone(resShape[:rank-2]), 1, resShape[rank-1])
	for _, pair := range [2][2]uint32{{m0, m1}, {m1, m0}} {
		postSlot, postNodes, okPost := peelHCUnsqueeze(g, pair[0], add, resShape, postUnsqShape, postShape, rank-1)
		if !okPost {
			continue
		}
		ySlot, yNodes, okY := peelHCUnsqueeze(g, pair[1], add, resShape, yUnsqShape, yShape, rank-2)
		if okY {
			return ySlot, postSlot, slices.Concat([]*ssaNode{mulNode}, mulAl, postNodes, yNodes), true
		}
	}
	return 0, 0, nil, false
}
