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
	fusedAddRMSNormRuleName  = "fused_add_rmsnorm"
	fusedAddRMSNormCatalogOp = "vxpu::fused_add_rmsnorm"
	fusedAddRMSNormWorkerOp  = "vxpu.fused_add_rmsnorm.default"
)

// +ssa:rule=fused_add_rmsnorm,catalog=vxpu::fused_add_rmsnorm,pure=vxpu.fused_add_rmsnorm.default,anchor=Add
type fusedAddRMSNormMatch struct {
	// Norm is the root RMSNorm node.
	Norm *ssaNode `ssa:"root,op=aten.rms_norm.default"`
	// Add is the residual addition feeding Norm through optional aliases.
	Add *ssaNode `ssa:"from=Norm.0:input,peel=aliases,op=aten.add.Tensor"`
	// X is the first residual addition operand.
	X uint32 `ssa:"arg=Add.0:self,dtype=$T:fp"`
	// Residual is the second residual addition operand.
	Residual uint32 `ssa:"arg=Add.1:other,dtype=$T,shape=$X"`
	// Weight is the RMSNorm weight tensor.
	Weight uint32 `ssa:"arg=Norm.2:weight,dtype=$T"`
	// NormOut is the RMSNorm output slot.
	NormOut uint32 `ssa:"out=Norm.0,dtype=$T,shape=$X"`
	// AddOut is the residual addition output slot.
	AddOut uint32 `ssa:"out=Add.0,dtype=$T,shape=$X"`
}

func (m *fusedAddRMSNormMatch) rewrite(g *ssaGraph, rw *ssaRewrite) bool {
	if !g.definedBefore(m.Weight, m.Add) {
		return false
	}
	_, normDim, _, eps, okNorm := parseRMSNorm(m.Norm.op)
	_, _, okAdd := matchResidualAdd(m.Add.op)
	xShape := g.meta(m.X).GetShape()
	if !okNorm || !okAdd || len(xShape) == 0 || xShape[len(xShape)-1] != normDim ||
		slices.ContainsFunc(xShape, func(d int64) bool { return d < 0 }) ||
		!slices.Equal(g.meta(m.Weight).GetShape(), []int64{normDim}) {
		return false
	}
	outs := rw.emit(&pb.FunctionOp{
		Op:            fusedAddRMSNormWorkerOp,
		UnpackOutputs: 2,
		Args: []*pb.OpArg{
			opSlotArg(m.X),
			opSlotArg(m.Residual),
			opSlotArg(m.Weight),
			{Kind: &pb.OpArg_FloatVal{FloatVal: eps}},
		},
		ProvenanceId: firstProvenance(m.Norm, m.Add),
	}, g.meta(m.NormOut), g.meta(m.AddOut))
	rw.replaceSlot(m.NormOut, outs[0])
	rw.replaceSlot(m.AddOut, outs[1])
	return true
}
