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
	"testing"

	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func testFP8Catalog(ops ...string) *planpb.KernelCatalog {
	cat := &planpb.KernelCatalog{}
	for _, op := range ops {
		cat.Bodies = append(cat.Bodies,
			&planpb.KernelBody{Op: op, Name: "gpu_triton", Devices: []string{"cuda"}},
			&planpb.KernelBody{Op: op, Name: "reference", Devices: []string{"cpu", "cuda", "tpu"}},
		)
	}
	return cat
}

func activeRewriteRulesForCatalog(cat *planpb.KernelCatalog, device string, rules []ssaRewriteRule) []ssaRewriteRule {
	return activeRewriteRulesWithLookup(device, rules, func(dev, op string) (int64, bool, bool) {
		return catalogOpMaxRowsForCatalog(cat, dev, op)
	})
}

func rewriteDefineFunctionWithCatalog(req *pb.DefineFunctionRequest, device string, cat *planpb.KernelCatalog) (*pb.DefineFunctionRequest, int) {
	active := activeRewriteRulesForCatalog(cat, device, defaultRewriteRules)
	if len(active) == 0 {
		return req, 0
	}
	return rewriteDefineFunctionWithRules(req, active)
}

func kwArg(name string, val *pb.OpArg) *pb.NamedOpArg {
	return &pb.NamedOpArg{Name: name, Value: val}
}
func intSeqArg(vals ...int64) *pb.OpArg {
	items := make([]*pb.OpArg, len(vals))
	for i, v := range vals {
		items[i] = intArg(v)
	}
	return seqArg(items...)
}

type fp8GraphBuilder struct {
	numInputs uint32
	ops       []*pb.FunctionOp
	meta      []*pb.SlotMeta
}

func newFP8Graph(inputs ...*pb.SlotMeta) *fp8GraphBuilder {
	return &fp8GraphBuilder{numInputs: uint32(len(inputs)), meta: append([]*pb.SlotMeta(nil), inputs...)}
}

func (b *fp8GraphBuilder) emit(op string, args []*pb.OpArg, kwargs []*pb.NamedOpArg, out *pb.SlotMeta, prov uint32) uint32 {
	slot := uint32(len(b.meta))
	b.ops = append(b.ops, &pb.FunctionOp{Op: op, Args: args, Kwargs: kwargs, ProvenanceId: prov})
	b.meta = append(b.meta, out)
	return slot
}

func (b *fp8GraphBuilder) cast(src uint32, dtype string, shape []int64) uint32 {
	return b.emit("aten._to_copy.default", []*pb.OpArg{slotArg(src)}, []*pb.NamedOpArg{kwArg("dtype", dtypeArg(dtype))}, testSlotMeta(dtype, shape...), 0)
}

func (b *fp8GraphBuilder) dequantDivisible(wSlot, sSlot uint32, lead []int64, d0, d1, bn, bk int64, dtype string) uint32 {
	sn, sk := d0/bn, d1/bk
	fullShape := append(append([]int64(nil), lead...), d0, d1)
	w4dShape := append(append([]int64(nil), lead...), sn, bn, sk, bk)
	s4dShape := append(append([]int64(nil), lead...), sn, 1, sk, 1)
	sShape := append(append([]int64(nil), lead...), sn, sk)

	wCast := b.cast(wSlot, dtype, fullShape)
	wView := b.emit("aten.reshape.default", []*pb.OpArg{slotArg(wCast), intSeqArg(w4dShape...)}, nil, testSlotMeta(dtype, w4dShape...), 0)
	sCast := b.cast(sSlot, dtype, sShape)
	sView := b.emit("aten.reshape.default", []*pb.OpArg{slotArg(sCast), intSeqArg(s4dShape...)}, nil, testSlotMeta(dtype, s4dShape...), 0)
	mul := b.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(wView), slotArg(sView)}, nil, testSlotMeta(dtype, w4dShape...), 0)
	return b.emit("aten.reshape.default", []*pb.OpArg{slotArg(mul), intSeqArg(fullShape...)}, nil, testSlotMeta(dtype, fullShape...), 0)
}

func (b *fp8GraphBuilder) dequantRepeatInterleave(wSlot, sSlot uint32, lead []int64, d0, d1, bn, bk int64, dtype string, withFullSlices bool) uint32 {
	sn, sk := (d0-1)/bn+1, (d1-1)/bk+1
	fullShape := append(append([]int64(nil), lead...), d0, d1)
	sShape := append(append([]int64(nil), lead...), sn, sk)
	rep0Shape := append(append([]int64(nil), lead...), sn*bn, sk)
	sl0Shape := append(append([]int64(nil), lead...), d0, sk)
	rep1Shape := append(append([]int64(nil), lead...), d0, sk*bk)

	s := b.cast(sSlot, dtype, sShape)
	s = b.emit("aten.repeat_interleave.self_int", []*pb.OpArg{slotArg(s), intArg(bn), intArg(-2)}, nil, testSlotMeta(dtype, rep0Shape...), 0)
	s = b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(s), intArg(-2), intArg(0), intArg(d0)}, nil, testSlotMeta(dtype, sl0Shape...), 0)
	if withFullSlices {
		// PyTorch tracing of [..., :n, :] emits a full-extent slice on the trailing ":" axis.
		s = b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(s), intArg(-1), intArg(0), intArg(math.MaxInt64), intArg(1)}, nil, testSlotMeta(dtype, sl0Shape...), 0)
	}
	s = b.emit("aten.repeat_interleave.self_int", []*pb.OpArg{slotArg(s), intArg(bk), intArg(-1)}, nil, testSlotMeta(dtype, rep1Shape...), 0)
	if withFullSlices && len(lead) > 0 {
		s = b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(s), intArg(0), intArg(0), intArg(math.MaxInt64)}, nil, testSlotMeta(dtype, rep1Shape...), 0)
	}
	s = b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(s), intArg(-1), intArg(0), intArg(d1)}, nil, testSlotMeta(dtype, fullShape...), 0)
	wCast := b.cast(wSlot, dtype, fullShape)
	return b.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(wCast), slotArg(s)}, nil, testSlotMeta(dtype, fullShape...), 0)
}

func (b *fp8GraphBuilder) build(outputs ...uint32) *pb.DefineFunctionRequest {
	return &pb.DefineFunctionRequest{
		SessionId:   "sess-fp8",
		NumInputs:   b.numInputs,
		Ops:         b.ops,
		OutputSlots: outputs,
		SlotMeta:    b.meta,
		Compile:     true,
		CompileMode: "reduce-overhead",
		Provenance:  &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}}},
	}
}

func TestFP8CatalogAndDeviceGating(t *testing.T) {
	b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2))
	w := b.dequantDivisible(1, 2, nil, 128, 256, 128, 128, "bfloat16")
	out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
	req := b.build(out)

	fullCat := testFP8Catalog(fp8BlockLinearCatalogOp, fp8BlockIndexedMatvecCatalogOp, fp8BlockGroupedMMCatalogOp)
	active := activeRewriteRulesForCatalog(fullCat, "cuda:0", defaultRewriteRules)
	var activeCatalog []string
	for _, r := range active {
		if r.catalogOp != "" {
			activeCatalog = append(activeCatalog, r.name)
		}
	}
	wantNames := []string{fp8BlockGroupedMMRuleName, fp8BlockIndexedMatvecRuleName, fp8BlockLinearRuleName, horizontalFP8RuleName}
	if len(activeCatalog) != len(wantNames) {
		t.Fatalf("active FP8 rules = %v, want %v", activeCatalog, wantNames)
	}
	for i, want := range wantNames {
		if activeCatalog[i] != want {
			t.Fatalf("activeCatalog[%d] = %q, want %q", i, activeCatalog[i], want)
		}
	}
	if _, summary := rewriteDefineFunctionWithRuleSummary(req, active); len(summary) != 1 || summary[0].GetRule() != fp8BlockLinearRuleName || summary[0].GetAppliedCount() != 1 {
		t.Fatalf("cuda:0 rule summary = %v, want [{%s 1}]", summary, fp8BlockLinearRuleName)
	}
	for _, dev := range []string{"cpu", "xla:0", "tpu", ""} {
		if got, n := rewriteDefineFunctionWithCatalog(req, dev, fullCat); n != 0 || got != req {
			t.Fatalf("device %q rewrites = %d, want 0", dev, n)
		}
		if got, n := rewriteDefineFunction(req, dev); n != 0 || got != req {
			t.Fatalf("default catalog device %q rewrites = %d, want 0", dev, n)
		}
	}
	if got, n := rewriteDefineFunctionWithCatalog(req, "cuda:0", &planpb.KernelCatalog{}); n != 0 || got != req {
		t.Fatalf("empty catalog rewrites = %d, want 0", n)
	}
	// External-fact-gated bodies must not enable a rewrite rule.
	factGatedCat := &planpb.KernelCatalog{
		Bodies: []*planpb.KernelBody{{
			Op:        fp8BlockLinearCatalogOp,
			Name:      "gpu_triton_special",
			Devices:   []string{"cuda"},
			Condition: &planpb.KernelCondition{RequireExternalFact: proto.String("custom_fact")},
		}},
	}
	if got, n := rewriteDefineFunctionWithCatalog(req, "cuda:0", factGatedCat); n != 0 || got != req {
		t.Fatalf("external-fact-gated catalog body rewrites = %d, want 0", n)
	}
	if _, _, ok := catalogOpMaxRows("cuda:0", fp8BlockLinearCatalogOp); ok {
		if _, n := rewriteDefineFunction(req, "cuda:0"); n != 1 {
			t.Fatalf("default catalog supports %s on cuda:0, got rewrites = %d, want 1", fp8BlockLinearCatalogOp, n)
		}
	}
}

func TestRewriteFP8BlockLinear(t *testing.T) {
	cat := testFP8Catalog(fp8BlockLinearCatalogOp)

	t.Run("linear_divisible_no_bias_preserves_metadata", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 512, 256), testSlotMeta("float32", 4, 2))
		w := b.dequantDivisible(1, 2, nil, 512, 256, 128, 128, "bfloat16")
		out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w)}, nil, testSlotMeta("bfloat16", 4, 512), 1)
		req := b.build(out)
		orig := proto.CloneOf(req)

		got, n := rewriteDefineFunctionWithCatalog(req, "cuda:0", cat)
		if n != 1 || !proto.Equal(req, orig) || len(got.GetOps()) != 1 {
			t.Fatalf("rewrites=%d mutated=%v len(ops)=%d", n, !proto.Equal(req, orig), len(got.GetOps()))
		}
		op := got.GetOps()[0]
		wantArgs := []*pb.OpArg{slotArg(0), slotArg(1), slotArg(2), noneArg(), intArg(128), intArg(128)}
		if op.GetOp() != fp8BlockLinearWorkerOp || op.GetProvenanceId() != 1 || len(op.GetArgs()) != len(wantArgs) {
			t.Fatalf("unexpected op: %v", op)
		}
		for i := range wantArgs {
			if !proto.Equal(op.GetArgs()[i], wantArgs[i]) {
				t.Fatalf("arg[%d] = %v, want %v", i, op.GetArgs()[i], wantArgs[i])
			}
		}
		if got.GetCompileMode() != "reduce-overhead" || !got.GetCompile() || !proto.Equal(got.GetProvenance(), orig.GetProvenance()) ||
			!proto.Equal(got.GetSlotMeta()[got.GetOutputSlots()[0]], testSlotMeta("bfloat16", 4, 512)) {
			t.Fatalf("metadata not preserved: %v", got)
		}
	})

	t.Run("linear_3d_nondivisible_repeat_interleave_with_full_slices_and_bias", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 2, 8, 256), testSlotMeta("float8_e4m3fn", 300, 256), testSlotMeta("float32", 3, 4), testSlotMeta("bfloat16", 300))
		w := b.dequantRepeatInterleave(1, 2, nil, 300, 256, 128, 64, "bfloat16", true)
		out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w), slotArg(3)}, nil, testSlotMeta("bfloat16", 2, 8, 300), 1)
		got, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat)
		if n != 1 || len(got.GetOps()) != 1 {
			t.Fatalf("rewrites=%d len(ops)=%d, want 1, 1", n, len(got.GetOps()))
		}
		op := got.GetOps()[0]
		if op.GetOp() != fp8BlockLinearWorkerOp || op.GetArgs()[3].GetValueSlot() != 3 ||
			op.GetArgs()[4].GetIntVal() != 128 || op.GetArgs()[5].GetIntVal() != 64 {
			t.Fatalf("unexpected emitted op: %v", op)
		}
	})

	t.Run("linear_expand_2d_with_full_slice_and_f32_to_f16_commutative_mul", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("float16", 4, 200), testSlotMeta("float8_e4m3fn", 150, 200), testSlotMeta("float32", 2, 2))
		s := b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(2), intArg(-1)}, nil, testSlotMeta("float32", 2, 2, 1), 0)
		s = b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(s), intArg(-3)}, nil, testSlotMeta("float32", 2, 1, 2, 1), 0)
		s = b.emit("aten.expand.default", []*pb.OpArg{slotArg(s), intSeqArg(2, 128, 2, 128)}, nil, testSlotMeta("float32", 2, 128, 2, 128), 0)
		s = b.emit("aten.reshape.default", []*pb.OpArg{slotArg(s), intSeqArg(256, 256)}, nil, testSlotMeta("float32", 256, 256), 0)
		s = b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(s), intArg(0), intArg(0), intArg(150)}, nil, testSlotMeta("float32", 150, 256), 0)
		s = b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(s), intArg(0), intArg(0), intArg(math.MaxInt64)}, nil, testSlotMeta("float32", 150, 256), 0)
		s = b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(s), intArg(1), intArg(0), intArg(200)}, nil, testSlotMeta("float32", 150, 200), 0)
		wF32 := b.cast(1, "float32", []int64{150, 200})
		mul := b.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(s), slotArg(wF32)}, nil, testSlotMeta("float32", 150, 200), 0)
		wF16 := b.cast(mul, "float16", []int64{150, 200})
		out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(wF16)}, nil, testSlotMeta("float16", 4, 150), 1)

		got, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat)
		if n != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != fp8BlockLinearWorkerOp ||
			got.GetOps()[0].GetArgs()[4].GetIntVal() != 128 || got.GetOps()[0].GetArgs()[5].GetIntVal() != 128 {
			t.Fatalf("rewrites=%d ops=%v", n, got.GetOps())
		}
	})

	t.Run("mm_with_transpose_and_addmm_with_bias", func(t *testing.T) {
		for _, tc := range []struct {
			name     string
			transOp  string
			transArg []*pb.OpArg
			withBias bool
		}{
			{"mm_t", "aten.t.default", nil, false},
			{"mm_transpose", "aten.transpose.int", []*pb.OpArg{intArg(0), intArg(1)}, false},
			{"addmm_permute", "aten.permute.default", []*pb.OpArg{intSeqArg(1, 0)}, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2), testSlotMeta("bfloat16", 128))
				w := b.dequantDivisible(1, 2, nil, 128, 256, 128, 128, "bfloat16")
				wt := b.emit(tc.transOp, append([]*pb.OpArg{slotArg(w)}, tc.transArg...), nil, testSlotMeta("bfloat16", 256, 128), 0)
				var out uint32
				if tc.withBias {
					out = b.emit("aten.addmm.default", []*pb.OpArg{slotArg(3), slotArg(0), slotArg(wt)},
						[]*pb.NamedOpArg{kwArg("beta", intArg(1)), kwArg("alpha", fltArg(1.0))}, testSlotMeta("bfloat16", 4, 128), 1)
				} else {
					out = b.emit("aten.mm.default", []*pb.OpArg{slotArg(0), slotArg(wt)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
				}
				got, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat)
				if n != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != fp8BlockLinearWorkerOp {
					t.Fatalf("rewrites=%d ops=%v", n, got.GetOps())
				}
				if tc.withBias && got.GetOps()[0].GetArgs()[3].GetValueSlot() != 3 {
					t.Fatalf("expected bias slot 3, got %v", got.GetOps()[0].GetArgs()[3])
				}
				if !tc.withBias && !isNoneArg(got.GetOps()[0].GetArgs()[3]) {
					t.Fatalf("expected None bias, got %v", got.GetOps()[0].GetArgs()[3])
				}
			})
		}
	})

	t.Run("shared_dequant_weight_kept_when_live_pruned_when_dead", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2))
		w := b.dequantDivisible(1, 2, nil, 128, 256, 128, 128, "bfloat16")
		out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
		got, n := rewriteDefineFunctionWithCatalog(b.build(out, w), "cuda:0", cat)
		if n != 1 || len(got.GetOps()) <= 1 || got.GetOps()[len(got.GetOps())-1].GetOp() != fp8BlockLinearWorkerOp {
			t.Fatalf("shared output dequant: rewrites=%d len(ops)=%d", n, len(got.GetOps()))
		}

		b2 := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("bfloat16", 2, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2))
		w2 := b2.dequantDivisible(2, 3, nil, 128, 256, 128, 128, "bfloat16")
		y1 := b2.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w2)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
		y2 := b2.emit("aten.linear.default", []*pb.OpArg{slotArg(1), slotArg(w2)}, nil, testSlotMeta("bfloat16", 2, 128), 1)
		if got2, n2 := rewriteDefineFunctionWithCatalog(b2.build(y1, y2), "cuda:0", cat); n2 != 2 || len(got2.GetOps()) != 2 {
			t.Fatalf("shared dead w: rewrites=%d len(ops)=%d, want 2, 2", n2, len(got2.GetOps()))
		}
	})
}

func TestRewriteFP8BlockIndexedMatvec(t *testing.T) {
	cat := testFP8Catalog(fp8BlockIndexedMatvecCatalogOp)

	t.Run("qwen4_index_tensor_bmm_squeeze_at_output", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 8, 256), testSlotMeta("float8_e4m3fn", 16, 128, 256), testSlotMeta("float32", 16, 1, 2), testSlotMeta("int64", 8))
		wSel := b.emit("aten.index.Tensor", []*pb.OpArg{slotArg(1), seqArg(slotArg(3))}, nil, testSlotMeta("float8_e4m3fn", 8, 128, 256), 0)
		sSel := b.emit("aten.index.Tensor", []*pb.OpArg{slotArg(2), seqArg(slotArg(3), noneArg(), noneArg())}, nil, testSlotMeta("float32", 8, 1, 2), 0)
		w := b.dequantDivisible(wSel, sSel, []int64{8}, 128, 256, 128, 128, "bfloat16")
		x3 := b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(0), intArg(-1)}, nil, testSlotMeta("bfloat16", 8, 256, 1), 0)
		bm := b.emit("aten.bmm.default", []*pb.OpArg{slotArg(w), slotArg(x3)}, nil, testSlotMeta("bfloat16", 8, 128, 1), 1)
		out := b.emit("aten.squeeze.dim", []*pb.OpArg{slotArg(bm), intArg(-1)}, nil, testSlotMeta("bfloat16", 8, 128), 1)

		got, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat)
		if n != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != fp8BlockIndexedMatvecWorkerOp {
			t.Fatalf("rewrites=%d ops=%v", n, got.GetOps())
		}
		wantArgs := []*pb.OpArg{slotArg(0), slotArg(1), slotArg(2), slotArg(3), intArg(128), intArg(128)}
		for i := range wantArgs {
			if !proto.Equal(got.GetOps()[0].GetArgs()[i], wantArgs[i]) {
				t.Fatalf("arg[%d] = %v, want %v", i, got.GetOps()[0].GetArgs()[i], wantArgs[i])
			}
		}
	})

	t.Run("index_select_uint8_widened_nondivisible_repeat_interleave", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 200), testSlotMeta("float8_e4m3fn", 8, 150, 200), testSlotMeta("float32", 8, 3, 2), testSlotMeta("uint8", 4))
		idx1 := b.cast(3, "int64", []int64{4})
		idx2 := b.cast(3, "int64", []int64{4})
		wSel := b.emit("aten.index_select.default", []*pb.OpArg{slotArg(1), intArg(0), slotArg(idx1)}, nil, testSlotMeta("float8_e4m3fn", 4, 150, 200), 0)
		sSel := b.emit("aten.index_select.default", []*pb.OpArg{slotArg(2), intArg(-3), slotArg(idx2)}, nil, testSlotMeta("float32", 4, 3, 2), 0)
		w := b.dequantRepeatInterleave(wSel, sSel, []int64{4}, 150, 200, 64, 128, "bfloat16", true)
		x3 := b.emit("aten.view.default", []*pb.OpArg{slotArg(0), intSeqArg(4, 200, 1)}, nil, testSlotMeta("bfloat16", 4, 200, 1), 0)
		bm := b.emit("aten.bmm.default", []*pb.OpArg{slotArg(w), slotArg(x3)}, nil, testSlotMeta("bfloat16", 4, 150, 1), 1)
		out := b.emit("aten.squeeze.dims", []*pb.OpArg{slotArg(bm), intSeqArg(-1)}, nil, testSlotMeta("bfloat16", 4, 150), 0)

		got, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat)
		if n != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetArgs()[3].GetValueSlot() != 3 ||
			got.GetOps()[0].GetArgs()[4].GetIntVal() != 64 || got.GetOps()[0].GetArgs()[5].GetIntVal() != 128 {
			t.Fatalf("rewrites=%d ops=%v", n, got.GetOps())
		}
	})

	t.Run("transformers_x_unsqueeze1_bmm_transposed_dequant_before_gather", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 8, 128, 256), testSlotMeta("float32", 8, 1, 2), testSlotMeta("int64", 4))
		wAll := b.dequantDivisible(1, 2, []int64{8}, 128, 256, 128, 128, "bfloat16")
		wSel := b.emit("aten.index.Tensor", []*pb.OpArg{slotArg(wAll), seqArg(slotArg(3))}, nil, testSlotMeta("bfloat16", 4, 128, 256), 0)
		wT := b.emit("aten.transpose.int", []*pb.OpArg{slotArg(wSel), intArg(1), intArg(2)}, nil, testSlotMeta("bfloat16", 4, 256, 128), 0)
		x3 := b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(0), intArg(1)}, nil, testSlotMeta("bfloat16", 4, 1, 256), 0)
		bm := b.emit("aten.bmm.default", []*pb.OpArg{slotArg(x3), slotArg(wT)}, nil, testSlotMeta("bfloat16", 4, 1, 128), 1)
		out := b.emit("aten.squeeze.dim", []*pb.OpArg{slotArg(bm), intArg(1)}, nil, testSlotMeta("bfloat16", 4, 128), 0)

		if got, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat); n != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != fp8BlockIndexedMatvecWorkerOp {
			t.Fatalf("rewrites=%d ops=%v", n, got.GetOps())
		}
	})

	t.Run("bmm_without_squeeze_and_3d_x_input", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256, 1), testSlotMeta("float8_e4m3fn", 8, 128, 256), testSlotMeta("float32", 8, 1, 2), testSlotMeta("int64", 4))
		wSel := b.emit("aten.index_select.default", []*pb.OpArg{slotArg(1), intArg(0), slotArg(3)}, nil, testSlotMeta("float8_e4m3fn", 4, 128, 256), 0)
		sSel := b.emit("aten.index_select.default", []*pb.OpArg{slotArg(2), intArg(0), slotArg(3)}, nil, testSlotMeta("float32", 4, 1, 2), 0)
		w := b.dequantDivisible(wSel, sSel, []int64{4}, 128, 256, 128, 128, "bfloat16")
		bm := b.emit("aten.bmm.default", []*pb.OpArg{slotArg(w), slotArg(0)}, nil, testSlotMeta("bfloat16", 4, 128, 1), 1)

		got, n := rewriteDefineFunctionWithCatalog(b.build(bm), "cuda:0", cat)
		if n != 1 || len(got.GetOps()) != 3 ||
			got.GetOps()[0].GetOp() != "aten.squeeze.dim" ||
			got.GetOps()[1].GetOp() != fp8BlockIndexedMatvecWorkerOp ||
			got.GetOps()[2].GetOp() != "aten.unsqueeze.default" {
			t.Fatalf("rewrites=%d ops=%v", n, got.GetOps())
		}
	})

	t.Run("backward_untransposed_bmm_rejected", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 128), testSlotMeta("float8_e4m3fn", 8, 128, 256), testSlotMeta("float32", 8, 1, 2), testSlotMeta("int64", 4))
		wSel := b.emit("aten.index.Tensor", []*pb.OpArg{slotArg(1), seqArg(slotArg(3))}, nil, testSlotMeta("float8_e4m3fn", 4, 128, 256), 0)
		sSel := b.emit("aten.index.Tensor", []*pb.OpArg{slotArg(2), seqArg(slotArg(3))}, nil, testSlotMeta("float32", 4, 1, 2), 0)
		w := b.dequantDivisible(wSel, sSel, []int64{4}, 128, 256, 128, 128, "bfloat16")
		g3 := b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(0), intArg(1)}, nil, testSlotMeta("bfloat16", 4, 1, 128), 0)
		bm := b.emit("aten.bmm.default", []*pb.OpArg{slotArg(g3), slotArg(w)}, nil, testSlotMeta("bfloat16", 4, 1, 256), 1)
		out := b.emit("aten.squeeze.dim", []*pb.OpArg{slotArg(bm), intArg(1)}, nil, testSlotMeta("bfloat16", 4, 256), 0)

		req := b.build(out)
		if got, n := rewriteDefineFunctionWithCatalog(req, "cuda:0", cat); n != 0 || got != req {
			t.Fatalf("backward un-transposed bmm must not match, got rewrites=%d", n)
		}
	})
}

func TestRewriteFP8BlockGroupedMM(t *testing.T) {
	cat := testFP8Catalog(fp8BlockGroupedMMCatalogOp)

	t.Run("forward_transpose_b_true_rectangular_blocks", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 32, 256), testSlotMeta("float8_e4m3fn", 8, 512, 256), testSlotMeta("float32", 8, 8, 2), testSlotMeta("int32", 8))
		w := b.dequantDivisible(1, 2, []int64{8}, 512, 256, 64, 128, "bfloat16")
		wt := b.emit("aten.transpose.int", []*pb.OpArg{slotArg(w), intArg(1), intArg(2)}, nil, testSlotMeta("bfloat16", 8, 256, 512), 0)
		out := b.emit("aten._grouped_mm.default", []*pb.OpArg{slotArg(0), slotArg(wt)},
			[]*pb.NamedOpArg{kwArg("offs", slotArg(3)), kwArg("out_dtype", dtypeArg("bfloat16"))}, testSlotMeta("bfloat16", 32, 512), 1)

		got, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat)
		wantArgs := []*pb.OpArg{slotArg(0), slotArg(1), slotArg(2), slotArg(3), intArg(64), intArg(128), boolArg(true)}
		if n != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != fp8BlockGroupedMMWorkerOp {
			t.Fatalf("rewrites=%d ops=%v", n, got.GetOps())
		}
		for i := range wantArgs {
			if !proto.Equal(got.GetOps()[0].GetArgs()[i], wantArgs[i]) {
				t.Fatalf("arg[%d] = %v, want %v", i, got.GetOps()[0].GetArgs()[i], wantArgs[i])
			}
		}
	})

	t.Run("backward_transpose_b_false_rectangular_blocks", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 32, 512), testSlotMeta("float8_e4m3fn", 8, 512, 256), testSlotMeta("float32", 8, 8, 2), testSlotMeta("int32", 8))
		w := b.dequantRepeatInterleave(1, 2, []int64{8}, 512, 256, 64, 128, "bfloat16", true)
		out := b.emit("aten._grouped_mm.default", []*pb.OpArg{slotArg(0), slotArg(w), slotArg(3)}, nil, testSlotMeta("bfloat16", 32, 256), 1)

		got, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat)
		wantArgs := []*pb.OpArg{slotArg(0), slotArg(1), slotArg(2), slotArg(3), intArg(128), intArg(64), boolArg(false)}
		if n != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != fp8BlockGroupedMMWorkerOp {
			t.Fatalf("rewrites=%d ops=%v", n, got.GetOps())
		}
		for i := range wantArgs {
			if !proto.Equal(got.GetOps()[0].GetArgs()[i], wantArgs[i]) {
				t.Fatalf("arg[%d] = %v, want %v", i, got.GetOps()[0].GetArgs()[i], wantArgs[i])
			}
		}
	})

	t.Run("grouped_mm_rejections", func(t *testing.T) {
		// Wrong offs dtype (int64 instead of int32).
		b1 := newFP8Graph(testSlotMeta("bfloat16", 8, 256), testSlotMeta("float8_e4m3fn", 4, 128, 256), testSlotMeta("float32", 4, 1, 2), testSlotMeta("int64", 4))
		w1 := b1.dequantDivisible(1, 2, []int64{4}, 128, 256, 128, 128, "bfloat16")
		wt1 := b1.emit("aten.transpose.int", []*pb.OpArg{slotArg(w1), intArg(1), intArg(2)}, nil, testSlotMeta("bfloat16", 4, 256, 128), 0)
		o1 := b1.emit("aten._grouped_mm.default", []*pb.OpArg{slotArg(0), slotArg(wt1), slotArg(3)}, nil, testSlotMeta("bfloat16", 8, 128), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b1.build(o1), "cuda:0", cat); n != 0 {
			t.Fatalf("int64 offs should be rejected, got n=%d", n)
		}

		// Non-None bias on _grouped_mm.
		b2 := newFP8Graph(testSlotMeta("bfloat16", 8, 256), testSlotMeta("float8_e4m3fn", 4, 128, 256), testSlotMeta("float32", 4, 1, 2), testSlotMeta("int32", 4), testSlotMeta("bfloat16", 4, 128))
		w2 := b2.dequantDivisible(1, 2, []int64{4}, 128, 256, 128, 128, "bfloat16")
		wt2 := b2.emit("aten.transpose.int", []*pb.OpArg{slotArg(w2), intArg(1), intArg(2)}, nil, testSlotMeta("bfloat16", 4, 256, 128), 0)
		o2 := b2.emit("aten._grouped_mm.default", []*pb.OpArg{slotArg(0), slotArg(wt2), slotArg(3), slotArg(4)}, nil, testSlotMeta("bfloat16", 8, 128), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b2.build(o2), "cuda:0", cat); n != 0 {
			t.Fatalf("grouped_mm with bias should be rejected, got n=%d", n)
		}

		// Mismatched out_dtype.
		b3 := newFP8Graph(testSlotMeta("bfloat16", 8, 256), testSlotMeta("float8_e4m3fn", 4, 128, 256), testSlotMeta("float32", 4, 1, 2), testSlotMeta("int32", 4))
		w3 := b3.dequantDivisible(1, 2, []int64{4}, 128, 256, 128, 128, "bfloat16")
		wt3 := b3.emit("aten.transpose.int", []*pb.OpArg{slotArg(w3), intArg(1), intArg(2)}, nil, testSlotMeta("bfloat16", 4, 256, 128), 0)
		o3 := b3.emit("aten._grouped_mm.default", []*pb.OpArg{slotArg(0), slotArg(wt3)},
			[]*pb.NamedOpArg{kwArg("offs", slotArg(3)), kwArg("out_dtype", dtypeArg("float32"))}, testSlotMeta("bfloat16", 8, 128), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b3.build(o3), "cuda:0", cat); n != 0 {
			t.Fatalf("grouped_mm with mismatched out_dtype should be rejected, got n=%d", n)
		}
	})
}

func TestRewriteFP8SoundRejections(t *testing.T) {
	cat := testFP8Catalog(fp8BlockLinearCatalogOp, fp8BlockIndexedMatvecCatalogOp, fp8BlockGroupedMMCatalogOp)

	t.Run("untyped_request", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2))
		w := b.dequantDivisible(1, 2, nil, 128, 256, 128, 128, "bfloat16")
		out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
		req := b.build(out)
		req.SlotMeta = nil
		if got, n := rewriteDefineFunctionWithCatalog(req, "cuda:0", cat); n != 0 || got != req {
			t.Fatalf("untyped request should not rewrite, got n=%d", n)
		}
	})

	t.Run("low_rank_scale_no_panic_and_broadcast_sliced_scale_rejected", func(t *testing.T) {
		// 0D per-tensor scale and 1D per-column scale must not panic and must not rewrite.
		for _, scaleShape := range [][]int64{{}, {256}} {
			b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", scaleShape...))
			wCast := b.cast(1, "bfloat16", []int64{128, 256})
			sCast := b.cast(2, "bfloat16", scaleShape)
			w := b.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(wCast), slotArg(sCast)}, nil, testSlotMeta("bfloat16", 128, 256), 0)
			out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
			if _, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat); n != 0 {
				t.Fatalf("scale shape %v must not rewrite, got n=%d", scaleShape, n)
			}
		}

		// Broadcast-sliced [1, 256] scale multiplied with [256, 256] weight must not miscompile.
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 256, 256), testSlotMeta("float32", 2, 2))
		s := b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(2), intArg(-1)}, nil, testSlotMeta("float32", 2, 2, 1), 0)
		s = b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(s), intArg(-3)}, nil, testSlotMeta("float32", 2, 1, 2, 1), 0)
		s = b.emit("aten.expand.default", []*pb.OpArg{slotArg(s), intSeqArg(2, 128, 2, 128)}, nil, testSlotMeta("float32", 2, 128, 2, 128), 0)
		s = b.emit("aten.reshape.default", []*pb.OpArg{slotArg(s), intSeqArg(256, 256)}, nil, testSlotMeta("float32", 256, 256), 0)
		s = b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(s), intArg(0), intArg(0), intArg(1)}, nil, testSlotMeta("float32", 1, 256), 0)
		s = b.cast(s, "bfloat16", []int64{1, 256})
		wCast := b.cast(1, "bfloat16", []int64{256, 256})
		w := b.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(wCast), slotArg(s)}, nil, testSlotMeta("bfloat16", 256, 256), 0)
		out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w)}, nil, testSlotMeta("bfloat16", 4, 256), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat); n != 0 {
			t.Fatalf("broadcast-sliced [1, 256] scale must not rewrite, got n=%d", n)
		}
	})

	t.Run("non_sequence_index_tensor_no_panic_and_uint8_mask_rejected", func(t *testing.T) {
		// Malformed non-sequence indices arg on aten.index.Tensor must not panic.
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 8, 128, 256), testSlotMeta("float32", 8, 1, 2), testSlotMeta("int64", 4))
		wSel := b.emit("aten.index.Tensor", []*pb.OpArg{slotArg(1), slotArg(3)}, nil, testSlotMeta("float8_e4m3fn", 4, 128, 256), 0)
		sSel := b.emit("aten.index.Tensor", []*pb.OpArg{slotArg(2), noneArg()}, nil, testSlotMeta("float32", 4, 1, 2), 0)
		w := b.dequantDivisible(wSel, sSel, []int64{4}, 128, 256, 128, 128, "bfloat16")
		x3 := b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(0), intArg(-1)}, nil, testSlotMeta("bfloat16", 4, 256, 1), 0)
		bm := b.emit("aten.bmm.default", []*pb.OpArg{slotArg(w), slotArg(x3)}, nil, testSlotMeta("bfloat16", 4, 128, 1), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b.build(bm), "cuda:0", cat); n != 0 {
			t.Fatalf("non-sequence aten.index.Tensor must not rewrite, got n=%d", n)
		}

		// Direct uint8 tensor on aten.index.Tensor is a boolean mask in PyTorch and must be rejected.
		b2 := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 8, 128, 256), testSlotMeta("float32", 8, 1, 2), testSlotMeta("uint8", 4))
		wSel2 := b2.emit("aten.index.Tensor", []*pb.OpArg{slotArg(1), seqArg(slotArg(3))}, nil, testSlotMeta("float8_e4m3fn", 4, 128, 256), 0)
		sSel2 := b2.emit("aten.index.Tensor", []*pb.OpArg{slotArg(2), seqArg(slotArg(3))}, nil, testSlotMeta("float32", 4, 1, 2), 0)
		w2 := b2.dequantDivisible(wSel2, sSel2, []int64{4}, 128, 256, 128, 128, "bfloat16")
		x32 := b2.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(0), intArg(-1)}, nil, testSlotMeta("bfloat16", 4, 256, 1), 0)
		bm2 := b2.emit("aten.bmm.default", []*pb.OpArg{slotArg(w2), slotArg(x32)}, nil, testSlotMeta("bfloat16", 4, 128, 1), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b2.build(bm2), "cuda:0", cat); n != 0 {
			t.Fatalf("direct uint8 aten.index.Tensor mask must not rewrite, got n=%d", n)
		}
	})

	t.Run("mismatched_bias_dtype_untransposed_mm_and_bad_addmm_scales", func(t *testing.T) {
		// Mismatched bias dtype (float32 bias with bfloat16 x) must be rejected.
		b0 := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2), testSlotMeta("float32", 128))
		w0 := b0.dequantDivisible(1, 2, nil, 128, 256, 128, 128, "bfloat16")
		o0 := b0.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w0), slotArg(3)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b0.build(o0), "cuda:0", cat); n != 0 {
			t.Fatalf("mismatched bias dtype must not rewrite, got n=%d", n)
		}

		// Un-transposed aten.mm must be rejected.
		b1 := newFP8Graph(testSlotMeta("bfloat16", 4, 128), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2))
		w1 := b1.dequantDivisible(1, 2, nil, 128, 256, 128, 128, "bfloat16")
		o1 := b1.emit("aten.mm.default", []*pb.OpArg{slotArg(0), slotArg(w1)}, nil, testSlotMeta("bfloat16", 4, 256), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b1.build(o1), "cuda:0", cat); n != 0 {
			t.Fatalf("un-transposed aten.mm must not rewrite, got n=%d", n)
		}

		// addmm with beta != 1 must be rejected.
		b2 := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2), testSlotMeta("bfloat16", 128))
		w2 := b2.dequantDivisible(1, 2, nil, 128, 256, 128, 128, "bfloat16")
		wt := b2.emit("aten.t.default", []*pb.OpArg{slotArg(w2)}, nil, testSlotMeta("bfloat16", 256, 128), 0)
		o2 := b2.emit("aten.addmm.default", []*pb.OpArg{slotArg(3), slotArg(0), slotArg(wt)},
			[]*pb.NamedOpArg{kwArg("beta", intArg(2))}, testSlotMeta("bfloat16", 4, 128), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b2.build(o2), "cuda:0", cat); n != 0 {
			t.Fatalf("addmm with beta=2 must not rewrite, got n=%d", n)
		}
	})

	t.Run("nonzero_slice_start_non_f32_scale_barrier_and_different_indices", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 2, 2))
		s := b.cast(2, "bfloat16", []int64{2, 2})
		s = b.emit("aten.repeat_interleave.self_int", []*pb.OpArg{slotArg(s), intArg(128), intArg(0)}, nil, testSlotMeta("bfloat16", 256, 2), 0)
		s = b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(s), intArg(0), intArg(128), intArg(256)}, nil, testSlotMeta("bfloat16", 128, 2), 0)
		s = b.emit("aten.repeat_interleave.self_int", []*pb.OpArg{slotArg(s), intArg(128), intArg(1)}, nil, testSlotMeta("bfloat16", 128, 256), 0)
		wCast := b.cast(1, "bfloat16", []int64{128, 256})
		w := b.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(wCast), slotArg(s)}, nil, testSlotMeta("bfloat16", 128, 256), 0)
		out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat); n != 0 {
			t.Fatalf("non-zero slice start must not rewrite, got n=%d", n)
		}

		// Non-float32 scale.
		b2 := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("bfloat16", 1, 2))
		w2 := b2.dequantDivisible(1, 2, nil, 128, 256, 128, 128, "bfloat16")
		o2 := b2.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w2)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b2.build(o2), "cuda:0", cat); n != 0 {
			t.Fatalf("non-float32 scale must not rewrite, got n=%d", n)
		}

		// Mutation barrier between dequant and linear.
		b3 := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2))
		w3 := b3.dequantDivisible(1, 2, nil, 128, 256, 128, 128, "bfloat16")
		_ = b3.emit("aten.copy_.default", []*pb.OpArg{slotArg(1), slotArg(1)}, nil, testSlotMeta("float8_e4m3fn", 128, 256), 0)
		o3 := b3.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w3)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b3.build(o3), "cuda:0", cat); n != 0 {
			t.Fatalf("mutation barrier must block rewrite, got n=%d", n)
		}

		// Mismatched expert index tensors for weight vs scale.
		b4 := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 8, 128, 256), testSlotMeta("float32", 8, 1, 2), testSlotMeta("int64", 4), testSlotMeta("int64", 4))
		wSel := b4.emit("aten.index.Tensor", []*pb.OpArg{slotArg(1), seqArg(slotArg(3))}, nil, testSlotMeta("float8_e4m3fn", 4, 128, 256), 0)
		sSel := b4.emit("aten.index.Tensor", []*pb.OpArg{slotArg(2), seqArg(slotArg(4))}, nil, testSlotMeta("float32", 4, 1, 2), 0)
		w4 := b4.dequantDivisible(wSel, sSel, []int64{4}, 128, 256, 128, 128, "bfloat16")
		x3 := b4.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(0), intArg(-1)}, nil, testSlotMeta("bfloat16", 4, 256, 1), 0)
		bm := b4.emit("aten.bmm.default", []*pb.OpArg{slotArg(w4), slotArg(x3)}, nil, testSlotMeta("bfloat16", 4, 128, 1), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b4.build(bm), "cuda:0", cat); n != 0 {
			t.Fatalf("mismatched expert index tensors must not rewrite, got n=%d", n)
		}
	})

	t.Run("does_not_peel_quantization_cast_past_fp8", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float32", 128, 256), testSlotMeta("float32", 1, 2))
		wFP8 := b.cast(1, "float8_e4m3fn", []int64{128, 256})
		w := b.dequantDivisible(wFP8, 2, nil, 128, 256, 128, 128, "bfloat16")
		out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(w)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
		got, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat)
		if n != 1 || len(got.GetOps()) != 2 || got.GetOps()[1].GetArgs()[1].GetValueSlot() != 3 {
			t.Fatalf("rewrites=%d ops=%v, want weight slot 3", n, got.GetOps())
		}
	})

	t.Run("rejects_malformed_unsqueeze_dim_and_expand_size_and_supports_unsafe_view", func(t *testing.T) {
		// Out-of-bounds unsqueeze dim=99 on scale broadcast must be rejected.
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2))
		wCast := b.cast(1, "bfloat16", []int64{128, 256})
		wView := b.emit("aten.view.default", []*pb.OpArg{slotArg(wCast), seqArg(intArg(1), intArg(128), intArg(2), intArg(128))}, nil, testSlotMeta("bfloat16", 1, 128, 2, 128), 0)
		s1 := b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(2), intArg(99)}, nil, testSlotMeta("float32", 1, 1, 2), 0)
		s2 := b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(s1), intArg(3)}, nil, testSlotMeta("float32", 1, 1, 2, 1), 0)
		sCast := b.cast(s2, "bfloat16", []int64{1, 1, 2, 1})
		mul := b.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(wView), slotArg(sCast)}, nil, testSlotMeta("bfloat16", 1, 128, 2, 128), 0)
		wOut := b.emit("aten.reshape.default", []*pb.OpArg{slotArg(mul), seqArg(intArg(128), intArg(256))}, nil, testSlotMeta("bfloat16", 128, 256), 0)
		out := b.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(wOut)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b.build(out), "cuda:0", cat); n != 0 {
			t.Fatalf("out-of-bounds unsqueeze dim must not rewrite, got n=%d", n)
		}

		// Non-int expand size on scale broadcast must be rejected.
		b2 := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 128, 256), testSlotMeta("float32", 1, 2))
		wCast2 := b2.cast(1, "bfloat16", []int64{128, 256})
		wView2 := b2.emit("aten.view.default", []*pb.OpArg{slotArg(wCast2), seqArg(intArg(1), intArg(128), intArg(2), intArg(128))}, nil, testSlotMeta("bfloat16", 1, 128, 2, 128), 0)
		sBC := b2.emit("aten.view.default", []*pb.OpArg{slotArg(2), seqArg(intArg(1), intArg(1), intArg(2), intArg(1))}, nil, testSlotMeta("float32", 1, 1, 2, 1), 0)
		sExp := b2.emit("aten.expand.default", []*pb.OpArg{slotArg(sBC), slotArg(0)}, nil, testSlotMeta("float32", 1, 128, 2, 128), 0)
		sCast2 := b2.cast(sExp, "bfloat16", []int64{1, 128, 2, 128})
		mul2 := b2.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(wView2), slotArg(sCast2)}, nil, testSlotMeta("bfloat16", 1, 128, 2, 128), 0)
		wOut2 := b2.emit("aten.reshape.default", []*pb.OpArg{slotArg(mul2), seqArg(intArg(128), intArg(256))}, nil, testSlotMeta("bfloat16", 128, 256), 0)
		out2 := b2.emit("aten.linear.default", []*pb.OpArg{slotArg(0), slotArg(wOut2)}, nil, testSlotMeta("bfloat16", 4, 128), 1)
		if _, n := rewriteDefineFunctionWithCatalog(b2.build(out2), "cuda:0", cat); n != 0 {
			t.Fatalf("non-int expand size must not rewrite, got n=%d", n)
		}

		// Valid _unsafe_view in scale broadcast and x3d lifting must still rewrite.
		b3 := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 8, 128, 256), testSlotMeta("float32", 8, 1, 2), testSlotMeta("int64", 4))
		wSel := b3.emit("aten.index.Tensor", []*pb.OpArg{slotArg(1), seqArg(slotArg(3))}, nil, testSlotMeta("float8_e4m3fn", 4, 128, 256), 0)
		sSel := b3.emit("aten.index.Tensor", []*pb.OpArg{slotArg(2), seqArg(slotArg(3))}, nil, testSlotMeta("float32", 4, 1, 2), 0)
		wCast3 := b3.cast(wSel, "bfloat16", []int64{4, 128, 256})
		wView3 := b3.emit("aten._unsafe_view.default", []*pb.OpArg{slotArg(wCast3), seqArg(intArg(4), intArg(1), intArg(128), intArg(2), intArg(128))}, nil, testSlotMeta("bfloat16", 4, 1, 128, 2, 128), 0)
		sBC3 := b3.emit("aten._unsafe_view.default", []*pb.OpArg{slotArg(sSel), seqArg(intArg(4), intArg(1), intArg(1), intArg(2), intArg(1))}, nil, testSlotMeta("float32", 4, 1, 1, 2, 1), 0)
		sCast3 := b3.cast(sBC3, "bfloat16", []int64{4, 1, 1, 2, 1})
		mul3 := b3.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(wView3), slotArg(sCast3)}, nil, testSlotMeta("bfloat16", 4, 1, 128, 2, 128), 0)
		wOut3 := b3.emit("aten._unsafe_view.default", []*pb.OpArg{slotArg(mul3), seqArg(intArg(4), intArg(128), intArg(256))}, nil, testSlotMeta("bfloat16", 4, 128, 256), 0)
		x3 := b3.emit("aten._unsafe_view.default", []*pb.OpArg{slotArg(0), seqArg(intArg(4), intArg(256), intArg(1))}, nil, testSlotMeta("bfloat16", 4, 256, 1), 0)
		bm := b3.emit("aten.bmm.default", []*pb.OpArg{slotArg(wOut3), slotArg(x3)}, nil, testSlotMeta("bfloat16", 4, 128, 1), 1)
		sq := b3.emit("aten._unsafe_view.default", []*pb.OpArg{slotArg(bm), seqArg(intArg(4), intArg(128))}, nil, testSlotMeta("bfloat16", 4, 128), 0)
		got3, n3 := rewriteDefineFunctionWithCatalog(b3.build(sq), "cuda:0", cat)
		if n3 != 1 || len(got3.GetOps()) != 1 || got3.GetOps()[0].GetOp() != fp8BlockIndexedMatvecWorkerOp || got3.GetOps()[0].GetArgs()[0].GetValueSlot() != 0 {
			t.Fatalf("valid _unsafe_view chain must rewrite to single op lifting x2d, got n=%d ops=%v", n3, got3.GetOps())
		}
	})
}
