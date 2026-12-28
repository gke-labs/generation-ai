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
	"math"
	"slices"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type hcSinkhornOpts struct {
	lead                                                                 []int64
	hc, scaleLen                                                         int64
	iters, midIterIdx, wrongDimIter                                      int
	eps, preEps, midIterEps, postScale                                   float64
	inputDtype, arithDtype                                               string
	useSoftmaxInt, useOpenSlices, keepdim                                bool
	useTensorScalarOps, commutePostMul, postMulIntArg, aliasPostSig      bool
	nonScalarSumAdd                                                      bool
	addAlpha                                                             *pb.OpArg
	mulKwargs                                                            []*pb.NamedOpArg
	halfTail, skipPost, wrongPost, barrier, roundTripMix, roundTripSlice bool
}

func defaultHCSinkhornOpts(lead []int64, hc int64, iters int) hcSinkhornOpts {
	return hcSinkhornOpts{
		lead: lead, hc: hc, scaleLen: 3, iters: iters,
		eps: 1e-6, preEps: 1e-6, postScale: 2.0,
		inputDtype: "float32", arithDtype: "float32", keepdim: true,
	}
}

func appendHCSinkhornOps(b *fnGraphBuilder, mixesSlot, scaleSlot, baseSlot uint32, o hcSinkhornOpts) (preOut, postOut, combOut uint32) {
	hc, w, dt := o.hc, (2+o.hc)*o.hc, o.arithDtype
	mixSh := append(slices.Clone(o.lead), w)
	hcSh, combFlatSh := append(slices.Clone(o.lead), hc), append(slices.Clone(o.lead), hc*hc)
	combSh := append(slices.Clone(o.lead), hc, hc)
	colSh, rowSh := append(slices.Clone(o.lead), 1, hc), append(slices.Clone(o.lead), hc, 1)
	addScalarOp, mulScalarOp := "aten.add.Scalar", "aten.mul.Scalar"
	if o.useTensorScalarOps {
		addScalarOp, mulScalarOp = "aten.add.Tensor", "aten.mul.Tensor"
	}
	scalarAdd := func(src uint32, val float64, sh []int64) uint32 {
		op := &pb.FunctionOp{Op: addScalarOp, Args: []*pb.OpArg{slotArg(src), fltArg(val)}}
		if o.addAlpha != nil {
			op.Kwargs = []*pb.NamedOpArg{{Name: "alpha", Value: o.addAlpha}}
		}
		return b.addOp(op, testSlotMeta(dt, sh...))
	}

	cast := func(s uint32, targetDt string, sh []int64) uint32 {
		return b.addOp(&pb.FunctionOp{
			Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(s)},
			Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: dtypeArg(targetDt)}},
		}, testSlotMeta(targetDt, sh...))
	}
	m, sc, base := mixesSlot, scaleSlot, baseSlot
	if o.inputDtype != dt {
		m, sc, base = cast(m, dt, mixSh), cast(sc, dt, []int64{o.scaleLen}), cast(base, dt, []int64{w})
	}
	if o.roundTripMix {
		m = cast(cast(m, "bfloat16", mixSh), dt, mixSh)
	}
	sliceArgs := func(src uint32, dim, start, end int64) []*pb.OpArg {
		st, en := intArg(start), intArg(end)
		if o.useOpenSlices && start == 0 {
			st = noneArg()
		}
		if o.useOpenSlices && end == w {
			en = intArg(math.MaxInt64)
		}
		return []*pb.OpArg{slotArg(src), intArg(dim), st, en, intArg(1)}
	}
	affine := func(start, end, scIdx int64, outSh []int64) uint32 {
		ms := b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: sliceArgs(m, int64(len(mixSh)-1), start, end)}, testSlotMeta(dt, outSh...))
		if o.roundTripSlice {
			ms = cast(cast(ms, "bfloat16", outSh), dt, outSh)
		}
		si := b.addOp(&pb.FunctionOp{Op: "aten.select.int", Args: []*pb.OpArg{slotArg(sc), intArg(0), intArg(scIdx)}}, testSlotMeta(dt))
		mul := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(ms), slotArg(si)}}, testSlotMeta(dt, outSh...))
		bs := b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: sliceArgs(base, 0, start, end)}, testSlotMeta(dt, end-start))
		return b.addOp(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(mul), slotArg(bs)}}, testSlotMeta(dt, outSh...))
	}

	sigPre := b.addOp(&pb.FunctionOp{Op: "aten.sigmoid.default", Args: []*pb.OpArg{slotArg(affine(0, hc, 0, hcSh))}, ProvenanceId: 1}, testSlotMeta(dt, hcSh...))
	preOut = scalarAdd(sigPre, o.preEps, hcSh)
	postOut = preOut
	if !o.skipPost {
		pStart, pEnd := hc, 2*hc
		if o.wrongPost {
			pStart, pEnd = 0, hc
		}
		sigPost := b.addOp(&pb.FunctionOp{Op: "aten.sigmoid.default", Args: []*pb.OpArg{slotArg(affine(pStart, pEnd, 1, hcSh))}}, testSlotMeta(dt, hcSh...))
		if o.aliasPostSig {
			sigPost = b.addOp(&pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(sigPost)}}, testSlotMeta(dt, hcSh...))
		}
		scaleArg := fltArg(o.postScale)
		if o.postMulIntArg {
			scaleArg = intArg(int64(o.postScale))
		}
		mulArgs := []*pb.OpArg{slotArg(sigPost), scaleArg}
		if o.commutePostMul {
			mulArgs = []*pb.OpArg{scaleArg, slotArg(sigPost)}
		}
		postOut = b.addOp(&pb.FunctionOp{Op: mulScalarOp, Args: mulArgs, Kwargs: o.mulKwargs}, testSlotMeta(dt, hcSh...))
	}

	combView := b.addOp(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(affine(2*hc, w, 2, combFlatSh)), intSeqOpArg(combSh)}}, testSlotMeta(dt, combSh...))
	smOp := &pb.FunctionOp{Op: "aten._softmax.default", Args: []*pb.OpArg{slotArg(combView), intArg(-1), boolArg(false)}, ProvenanceId: 2}
	if o.useSoftmaxInt {
		smOp = &pb.FunctionOp{Op: "aten.softmax.int", Args: []*pb.OpArg{slotArg(combView), intArg(-1), noneArg()}, ProvenanceId: 2}
	}
	comb := scalarAdd(b.addOp(smOp, testSlotMeta(dt, combSh...)), o.eps, combSh)
	if o.barrier {
		comb = b.addOp(&pb.FunctionOp{Op: "aten.add_.Scalar", Args: []*pb.OpArg{slotArg(comb), fltArg(0.0)}}, testSlotMeta(dt, combSh...))
	}
	normStep := func(cur uint32, dim int64, sumSh []int64, stepEps float64) uint32 {
		sumOp := b.addOp(&pb.FunctionOp{Op: "aten.sum.dim_IntList", Args: []*pb.OpArg{slotArg(cur), seqArg(intArg(dim)), boolArg(o.keepdim)}}, testSlotMeta(dt, sumSh...))
		var den uint32
		if o.nonScalarSumAdd {
			den = b.addOp(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(sumOp), slotArg(sumOp)}}, testSlotMeta(dt, sumSh...))
		} else {
			den = scalarAdd(sumOp, stepEps, sumSh)
		}
		return b.addOp(&pb.FunctionOp{Op: "aten.div.Tensor", Args: []*pb.OpArg{slotArg(cur), slotArg(den)}}, testSlotMeta(dt, combSh...))
	}
	comb = normStep(comb, -2, colSh, o.eps)
	for i := 1; i < o.iters; i++ {
		rowEps, colDim, colS := o.eps, int64(-2), colSh
		if o.midIterIdx == i && o.midIterEps != 0 {
			rowEps = o.midIterEps
		}
		if o.wrongDimIter == i {
			colDim, colS = -1, rowSh
		}
		comb = normStep(normStep(comb, -1, rowSh, rowEps), colDim, colS, o.eps)
	}
	if o.halfTail {
		comb = normStep(comb, -1, rowSh, o.eps)
	}
	return preOut, postOut, comb
}

func buildHCSinkhornReq(o hcSinkhornOpts) *pb.DefineFunctionRequest {
	w := (2 + o.hc) * o.hc
	b := newFnGraph("hc_sinkhorn_test",
		testSlotMeta(o.inputDtype, append(slices.Clone(o.lead), w)...),
		testSlotMeta(o.inputDtype, o.scaleLen), testSlotMeta(o.inputDtype, w),
	)
	pre, post, comb := appendHCSinkhornOps(b, 0, 1, 2, o)
	b.req.OutputSlots = []uint32{pre, post, comb}
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}}}
	return b.req
}

func TestRewriteDefineFunction_HCSinkhorn(t *testing.T) {
	cases := []struct {
		name string
		opts hcSinkhornOpts
	}{
		{"deepseek_v41_hc4_iters20", func() hcSinkhornOpts {
			o := defaultHCSinkhornOpts([]int64{2, 5}, 4, 20)
			o.useOpenSlices = true
			return o
		}()},
		{"deepseek_v41_tensor_scalar_overloads", func() hcSinkhornOpts {
			o := defaultHCSinkhornOpts([]int64{1, 1}, 4, 20)
			o.inputDtype, o.useOpenSlices, o.useTensorScalarOps = "bfloat16", true, true
			return o
		}()},
		{"tensor_scalar_alpha1_commuted_int_and_alias", func() hcSinkhornOpts {
			o := defaultHCSinkhornOpts([]int64{2, 3}, 4, 4)
			o.useTensorScalarOps = true
			o.addAlpha = intArg(1)
			o.commutePostMul, o.postMulIntArg, o.aliasPostSig = true, true, true
			return o
		}()},
		{"small_hc2_iters4", defaultHCSinkhornOpts([]int64{3}, 2, 4)},
		{"bf16_inputs_softmax_int_iters1", func() hcSinkhornOpts {
			o := defaultHCSinkhornOpts([]int64{1, 4}, 4, 1)
			o.inputDtype, o.useSoftmaxInt = "bfloat16", true
			return o
		}()},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := buildHCSinkhornReq(tc.opts)
			snapshot := proto.CloneOf(req)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if !proto.Equal(req, snapshot) {
				t.Fatalf("rewriteDefineFunctionForDevice mutated caller request")
			}
			if len(summary) != 1 || summary[0].GetRule() != hcSinkhornRuleName || summary[0].GetAppliedCount() != 1 || len(got.GetOps()) != 1 {
				t.Fatalf("summary=%v ops=%v, want [%s:1] and 1 op", summary, opNamesOf(got), hcSinkhornRuleName)
			}
			op := got.GetOps()[0]
			if op.GetOp() != hcSinkhornWorkerOp || op.GetUnpackOutputs() != 3 || len(op.GetArgs()) != 6 || op.GetProvenanceId() != 2 ||
				op.GetArgs()[0].GetValueSlot() != 0 || op.GetArgs()[1].GetValueSlot() != 1 || op.GetArgs()[2].GetValueSlot() != 2 ||
				op.GetArgs()[3].GetIntVal() != tc.opts.hc || op.GetArgs()[4].GetIntVal() != int64(tc.opts.iters) ||
				op.GetArgs()[5].GetFloatVal() != tc.opts.eps || !slices.Equal(got.GetOutputSlots(), []uint32{3, 4, 5}) {
				t.Fatalf("unexpected rewritten op=%+v outputs=%v", op, got.GetOutputSlots())
			}
		})
	}
	t.Run("narrowing_roundtrip_on_mixes_preserves_quantization", func(t *testing.T) {
		o := defaultHCSinkhornOpts([]int64{2}, 4, 4)
		o.roundTripMix = true
		got, summary := rewriteDefineFunctionForDevice(buildHCSinkhornReq(o), "cuda:0")
		if len(summary) != 1 || len(got.GetOps()) != 2 || got.GetOps()[0].GetOp() != "aten._to_copy.default" ||
			got.GetOps()[1].GetOp() != hcSinkhornWorkerOp || got.GetOps()[1].GetArgs()[0].GetValueSlot() != 3 {
			t.Fatalf("narrowing cast must stay intact: summary=%v ops=%v", summary, opNamesOf(got))
		}
	})
}

func TestRewriteDefineFunction_HCSinkhornWhileLoopBody(t *testing.T) {
	o := defaultHCSinkhornOpts([]int64{1, 1}, 4, 20)
	w := (2 + o.hc) * o.hc
	body := newFnGraph("loop_body", testSlotMeta("int64", 1), testSlotMeta("float32", 1, 1, w), testSlotMeta("float32", 3), testSlotMeta("float32", w))
	nextStep := body.addOp(&pb.FunctionOp{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(1)}}, testSlotMeta("int64", 1))
	pre, post, comb := appendHCSinkhornOps(body, 1, 2, 3, o)
	body.req.OutputSlots = []uint32{nextStep, pre, post, comb}
	cond := newFnGraph("loop_cond", body.req.GetSlotMeta()[:4]...)
	cond.req.OutputSlots = []uint32{cond.addOp(&pb.FunctionOp{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(4)}}, testSlotMeta("bool", 1))}

	req := &pb.DefineFunctionRequest{
		Name: "decode_loop", NumInputs: 4,
		Ops: []*pb.FunctionOp{{
			UnpackOutputs: 4,
			WhileLoop: &pb.WhileLoopOp{
				CarriedSlots: []uint32{0, 1, 2, 3},
				Cond:         &pb.FunctionSubgraph{NumInputs: 4, Ops: cond.req.GetOps(), OutputSlots: cond.req.GetOutputSlots(), SlotMeta: cond.req.GetSlotMeta()},
				Body:         &pb.FunctionSubgraph{NumInputs: 4, Ops: body.req.GetOps(), OutputSlots: body.req.GetOutputSlots(), SlotMeta: body.req.GetSlotMeta()},
			},
		}},
		OutputSlots: []uint32{4, 5, 6, 7},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("int64", 1), testSlotMeta("float32", 1, 1, w), testSlotMeta("float32", 3), testSlotMeta("float32", w),
			testSlotMeta("int64", 1), testSlotMeta("float32", 1, 1, 4), testSlotMeta("float32", 1, 1, 4), testSlotMeta("float32", 1, 1, 4, 4),
		},
		Provenance: &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}}},
	}
	got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
	bodyOps := got.GetOps()[0].GetWhileLoop().GetBody().GetOps()
	if len(summary) != 1 || summary[0].GetRule() != hcSinkhornRuleName || len(bodyOps) != 2 ||
		bodyOps[1].GetOp() != hcSinkhornWorkerOp || bodyOps[1].GetArgs()[3].GetIntVal() != 4 || bodyOps[1].GetArgs()[4].GetIntVal() != 20 {
		t.Fatalf("unexpected while_loop rewrite: summary=%v bodyOps=%v", summary, bodyOps)
	}
}

func TestRewriteDefineFunction_HCSinkhornDeviceGatingAndNegatives(t *testing.T) {
	for _, dev := range []string{"cpu", "tpu", "xla:0", ""} {
		t.Run("device_"+dev, func(t *testing.T) {
			req := buildHCSinkhornReq(defaultHCSinkhornOpts([]int64{1, 2}, 4, 4))
			if got, summary := rewriteDefineFunctionForDevice(req, dev); len(summary) != 0 || got != req {
				t.Fatalf("device %q: expected no rewrite, got summary=%v", dev, summary)
			}
		})
	}
	negCases := []struct {
		name   string
		mutate func(*hcSinkhornOpts)
	}{
		{"non_power_of_two_hc_mult", func(o *hcSinkhornOpts) { o.hc = 3 }},
		{"hc_mult_exceeds_max_tile", func(o *hcSinkhornOpts) { o.hc = 128 }},
		{"non_fp32_arithmetic", func(o *hcSinkhornOpts) { o.inputDtype, o.arithDtype = "bfloat16", "bfloat16" }},
		{"roundtrip_narrowing_cast_after_slice", func(o *hcSinkhornOpts) { o.roundTripSlice = true }},
		{"mismatched_pre_eps", func(o *hcSinkhornOpts) { o.preEps = 1e-5 }},
		{"mismatched_mid_iter_eps", func(o *hcSinkhornOpts) { o.midIterIdx, o.midIterEps = 2, 1e-5 }},
		{"negative_eps", func(o *hcSinkhornOpts) { o.eps, o.preEps = -1e-6, -1e-6 }},
		{"wrong_post_scale", func(o *hcSinkhornOpts) { o.postScale = 3.0 }},
		{"wrong_reduction_dim", func(o *hcSinkhornOpts) { o.wrongDimIter = 2 }},
		{"keepdim_false", func(o *hcSinkhornOpts) { o.keepdim = false }},
		{"half_iteration_tail", func(o *hcSinkhornOpts) { o.halfTail = true }},
		{"missing_post_branch", func(o *hcSinkhornOpts) { o.skipPost = true }},
		{"wrong_post_slice", func(o *hcSinkhornOpts) { o.wrongPost = true }},
		{"wrong_scale_len", func(o *hcSinkhornOpts) { o.scaleLen = 4 }},
		{"mutation_barrier_before_col_norm", func(o *hcSinkhornOpts) { o.barrier = true }},
		{"tensor_add_non_unit_alpha", func(o *hcSinkhornOpts) { o.useTensorScalarOps, o.addAlpha = true, intArg(2) }},
		{"tensor_add_non_scalar_other", func(o *hcSinkhornOpts) { o.useTensorScalarOps, o.nonScalarSumAdd = true, true }},
		{"tensor_mul_extra_kwarg", func(o *hcSinkhornOpts) {
			o.useTensorScalarOps = true
			o.mulKwargs = []*pb.NamedOpArg{{Name: "alpha", Value: intArg(1)}}
		}},
		{"tensor_mul_nan_scalar", func(o *hcSinkhornOpts) { o.useTensorScalarOps, o.postScale = true, math.NaN() }},
		{"scalar_mul_commuted_rejected", func(o *hcSinkhornOpts) { o.commutePostMul = true }},
	}
	for _, tc := range negCases {
		t.Run(tc.name, func(t *testing.T) {
			o := defaultHCSinkhornOpts([]int64{2}, 4, 4)
			tc.mutate(&o)
			req := buildHCSinkhornReq(o)
			before := proto.CloneOf(req)
			if got, summary := rewriteDefineFunctionForDevice(req, "cuda:0"); len(summary) != 0 || got != req || !proto.Equal(got, before) {
				t.Fatalf("expected no rewrite for %s, got summary=%v ops=%v", tc.name, summary, opNamesOf(got))
			}
		})
	}
}

func TestHCSinkhornNumericalParity(t *testing.T) {
	// Verify rewritten (hc, iters, eps) args match Sinkhorn-Knopp fp32/fp64 parity
	// and converge to a doubly stochastic matrix.
	for _, tc := range []struct {
		hc    int64
		iters int
	}{{4, 20}, {2, 4}} {
		req := buildHCSinkhornReq(defaultHCSinkhornOpts([]int64{1}, tc.hc, tc.iters))
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != hcSinkhornWorkerOp {
			t.Fatalf("hc=%d iters=%d: rewrite failed: summary=%v", tc.hc, tc.iters, summary)
		}
		op := got.GetOps()[0]
		hc, iters, eps := int(op.GetArgs()[3].GetIntVal()), int(op.GetArgs()[4].GetIntVal()), op.GetArgs()[5].GetFloatVal()
		w := (2 + hc) * hc
		mixes, scale, base := make([]float64, w), []float64{0.35, -0.25, 0.5}, make([]float64, w)
		for i := range mixes {
			mixes[i], base[i] = math.Sin(float64(i)*0.7+0.3)*0.8, math.Cos(float64(i)*0.5)*0.1
		}
		run := func(fp32 bool) []float64 {
			q := func(v float64) float64 {
				if fp32 {
					return float64(float32(v))
				}
				return v
			}
			out := make([]float64, 2*hc+hc*hc)
			c := out[2*hc:]
			for i := range hc {
				out[i] = q(q(1.0/(1.0+math.Exp(-q(q(mixes[i]*scale[0])+base[i])))) + eps)
				out[hc+i] = q(2.0 * q(1.0/(1.0+math.Exp(-q(q(mixes[hc+i]*scale[1])+base[hc+i])))))
				for j := range hc {
					c[i*hc+j] = q(q(mixes[2*hc+i*hc+j]*scale[2]) + base[2*hc+i*hc+j])
				}
				maxV, s := slices.Max(c[i*hc:(i+1)*hc]), 0.0
				for j := range hc {
					c[i*hc+j] = q(math.Exp(q(c[i*hc+j] - maxV)))
					s = q(s + c[i*hc+j])
				}
				for j := range hc {
					c[i*hc+j] = q(q(c[i*hc+j]/s) + eps)
				}
			}
			norm := func(byRow bool) {
				for a := range hc {
					s := 0.0
					for b := range hc {
						if byRow {
							s = q(s + c[a*hc+b])
						} else {
							s = q(s + c[b*hc+a])
						}
					}
					for b := range hc {
						if byRow {
							c[a*hc+b] = q(c[a*hc+b] / q(s+eps))
						} else {
							c[b*hc+a] = q(c[b*hc+a] / q(s+eps))
						}
					}
				}
			}
			norm(false)
			for range iters - 1 {
				norm(true)
				norm(false)
			}
			return out
		}
		ref64, got32 := run(false), run(true)
		for i := range got32 {
			if d := math.Abs(got32[i] - ref64[i]); d > 1e-5 {
				t.Fatalf("hc=%d iters=%d out[%d]=%g want %g (diff %g)", hc, iters, i, got32[i], ref64[i], d)
			}
		}
		for i := range hc {
			var rowSum, colSum float64
			for j := range hc {
				rowSum, colSum = rowSum+got32[2*hc+i*hc+j], colSum+got32[2*hc+j*hc+i]
			}
			if math.Abs(rowSum-1) > 1e-4 || math.Abs(colSum-1) > 1e-4 {
				t.Fatalf("hc=%d iters=%d idx=%d: rowSum=%f colSum=%f", hc, iters, i, rowSum, colSum)
			}
		}
	}
}
