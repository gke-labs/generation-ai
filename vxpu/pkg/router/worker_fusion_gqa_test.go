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

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func boolArg(v bool) *pb.OpArg  { return &pb.OpArg{Kind: &pb.OpArg_BoolVal{BoolVal: v}} }
func noneArg() *pb.OpArg        { return &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}} }
func devArg(d string) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_DeviceVal{DeviceVal: d}} }
func dtArg(d string) *pb.OpArg  { return &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: d}} }

type gqaGraphBuilder struct {
	req *pb.DefineFunctionRequest
}

func newGQAGraphBuilder(name string) *gqaGraphBuilder {
	return &gqaGraphBuilder{req: &pb.DefineFunctionRequest{SessionId: "sess-gqa", Name: name, Compile: true}}
}

func (b *gqaGraphBuilder) input(dtype string, shape ...int64) uint32 {
	slot := uint32(len(b.req.SlotMeta))
	b.req.NumInputs++
	b.req.SlotMeta = append(b.req.SlotMeta, testSlotMeta(dtype, shape...))
	return slot
}

func (b *gqaGraphBuilder) op(name string, meta *pb.SlotMeta, args []*pb.OpArg, kwargs ...*pb.NamedOpArg) uint32 {
	slot := uint32(len(b.req.SlotMeta))
	b.req.Ops = append(b.req.Ops, &pb.FunctionOp{Op: name, Args: args, Kwargs: kwargs})
	b.req.SlotMeta = append(b.req.SlotMeta, meta)
	return slot
}

func (b *gqaGraphBuilder) opMulti(name string, metas []*pb.SlotMeta, args []*pb.OpArg, kwargs ...*pb.NamedOpArg) []uint32 {
	start := uint32(len(b.req.SlotMeta))
	b.req.Ops = append(b.req.Ops, &pb.FunctionOp{Op: name, UnpackOutputs: uint32(len(metas)), Args: args, Kwargs: kwargs})
	b.req.SlotMeta = append(b.req.SlotMeta, metas...)
	outs := make([]uint32, len(metas))
	for i := range outs {
		outs[i] = start + uint32(i)
	}
	return outs
}

func (b *gqaGraphBuilder) causalMask(cp uint32, m, sMax int64) uint32 {
	pos := b.op("aten.arange.default", testSlotMeta("int64", sMax), []*pb.OpArg{intArg(sMax)}, &pb.NamedOpArg{Name: "device", Value: devArg("cuda:0")})
	pos2 := b.op("aten.unsqueeze.default", testSlotMeta("int64", 1, sMax), []*pb.OpArg{slotArg(pos), intArg(0)})
	cp2 := b.op("aten.unsqueeze.default", testSlotMeta("int64", m, 1), []*pb.OpArg{slotArg(cp), intArg(1)})
	m2 := b.op("aten.le.Tensor", testSlotMeta("bool", m, sMax), []*pb.OpArg{slotArg(pos2), slotArg(cp2)})
	m3 := b.op("aten.unsqueeze.default", testSlotMeta("bool", 1, m, sMax), []*pb.OpArg{slotArg(m2), intArg(0)})
	return b.op("aten.unsqueeze.default", testSlotMeta("bool", 1, 1, m, sMax), []*pb.OpArg{slotArg(m3), intArg(0)})
}

func (b *gqaGraphBuilder) repeatKV(cache uint32, bsz, hkv, group, sMax, headDim int64, dtype string, withSlice, viaContigView bool) uint32 {
	cur := cache
	if withSlice {
		cur = b.op("aten.slice.Tensor", testSlotMeta(dtype, bsz, hkv, sMax, headDim), []*pb.OpArg{slotArg(cur), intArg(0), intArg(0), intArg(math.MaxInt64)})
	}
	u := b.op("aten.unsqueeze.default", testSlotMeta(dtype, bsz, hkv, 1, sMax, headDim), []*pb.OpArg{slotArg(cur), intArg(2)})
	e := b.op("aten.expand.default", testSlotMeta(dtype, bsz, hkv, group, sMax, headDim), []*pb.OpArg{slotArg(u), seqArg(intArg(bsz), intArg(hkv), intArg(group), intArg(sMax), intArg(headDim))})
	if viaContigView {
		c := b.op("aten.contiguous.default", testSlotMeta(dtype, bsz, hkv, group, sMax, headDim), []*pb.OpArg{slotArg(e)})
		return b.op("aten.view.default", testSlotMeta(dtype, bsz, hkv*group, sMax, headDim), []*pb.OpArg{slotArg(c), seqArg(intArg(bsz), intArg(hkv*group), intArg(sMax), intArg(headDim))})
	}
	return b.op("aten.reshape.default", testSlotMeta(dtype, bsz, hkv*group, sMax, headDim), []*pb.OpArg{slotArg(e), seqArg(intArg(bsz), intArg(hkv*group), intArg(sMax), intArg(headDim))})
}

func (b *gqaGraphBuilder) build(outputs ...uint32) *pb.DefineFunctionRequest {
	b.req.OutputSlots = outputs
	return b.req
}

func baseNativeGQAReq(bsz, hq, hkv, m, sMax, headDim int64) *pb.DefineFunctionRequest {
	b := newGQAGraphBuilder("decode_native_gqa")
	b.req.CompileMode = "reduce-overhead"
	q := b.input("bfloat16", bsz, hq, m, headDim)
	k := b.input("bfloat16", bsz, hkv, sMax, headDim)
	v := b.input("bfloat16", bsz, hkv, sMax, headDim)
	cp := b.input("int64", m)
	mask := b.causalMask(cp, m, sMax)
	out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", bsz, hq, m, headDim),
		[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v)},
		&pb.NamedOpArg{Name: "attn_mask", Value: slotArg(mask)},
		&pb.NamedOpArg{Name: "dropout_p", Value: fltArg(0)},
		&pb.NamedOpArg{Name: "is_causal", Value: boolArg(false)},
		&pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)},
	)
	b.req.Ops[len(b.req.Ops)-1].ProvenanceId = 1
	b.req.Provenance = &pb.FunctionProvenance{
		ModulePaths: []string{"model.layers.0.self_attn"},
		ModuleTypes: []string{"Attention"},
		Modules:     []*pb.ModuleScope{{PathId: 1, TypeId: 1}},
		Entries:     []*pb.OpProvenance{{ModuleId: 1}},
	}
	return b.build(out)
}

func assertGQAAttentionOp(t *testing.T, op *pb.FunctionOp, q, k, v, cp uint32, wantScale float64) {
	t.Helper()
	if op.GetOp() != gqaAttentionWorkerOp || op.GetUnpackOutputs() != 0 || len(op.GetArgs()) != 5 || len(op.GetKwargs()) != 0 {
		t.Fatalf("unexpected gqa_attention op: %+v", op)
	}
	for i, ws := range []uint32{q, k, v, cp} {
		if got := op.GetArgs()[i].GetValueSlot(); got != ws {
			t.Fatalf("arg[%d] slot = %d, want %d", i, got, ws)
		}
	}
	if got := op.GetArgs()[4].GetFloatVal(); math.Abs(got-wantScale) > 1e-12 {
		t.Fatalf("scale = %v, want %v", got, wantScale)
	}
}

func TestRewriteDefineFunction_GQAAttention_NativeEnableGQA(t *testing.T) {
	orig := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
	before := proto.CloneOf(orig)

	got, fused := rewriteDefineFunction(orig, "cuda:0")
	if fused != 1 || !proto.Equal(orig, before) || len(got.GetOps()) != 1 {
		t.Fatalf("fused=%d len(Ops)=%d mutated=%v", fused, len(got.GetOps()), !proto.Equal(orig, before))
	}
	assertGQAAttentionOp(t, got.GetOps()[0], 0, 1, 2, 3, 1.0/math.Sqrt(128))
	if got.GetOps()[0].GetProvenanceId() != 1 || got.GetCompileMode() != "reduce-overhead" || !proto.Equal(got.GetProvenance(), orig.GetProvenance()) {
		t.Fatalf("Provenance or CompileMode not preserved")
	}
	if len(got.GetOutputSlots()) != 1 || got.GetOutputSlots()[0] != 4 || len(got.GetSlotMeta()) != 5 {
		t.Fatalf("unexpected outputs=%v slotMeta=%d", got.GetOutputSlots(), len(got.GetSlotMeta()))
	}

	// 4D transformers-style ge(cp[None,None,:,None], arange(0, 512, 1)[None,None,None,:])
	// with int32 cache_position widened via to(int64) and explicit scale=None.
	b := newGQAGraphBuilder("decode_ge_4d")
	q := b.input("float16", 2, 16, 4, 64)
	k := b.input("float16", 2, 4, 512, 64)
	v := b.input("float16", 2, 4, 512, 64)
	cp := b.input("int32", 4)
	cp64 := b.op("aten.to.dtype", testSlotMeta("int64", 4), []*pb.OpArg{slotArg(cp)}, &pb.NamedOpArg{Name: "dtype", Value: dtArg("int64")})
	cp2 := b.op("aten.unsqueeze.default", testSlotMeta("int64", 1, 4), []*pb.OpArg{slotArg(cp64), intArg(0)})
	cp3 := b.op("aten.unsqueeze.default", testSlotMeta("int64", 1, 1, 4), []*pb.OpArg{slotArg(cp2), intArg(1)})
	cp4 := b.op("aten.unsqueeze.default", testSlotMeta("int64", 1, 1, 4, 1), []*pb.OpArg{slotArg(cp3), intArg(3)})
	pos := b.op("aten.arange.start_step", testSlotMeta("int64", 512), []*pb.OpArg{intArg(0), intArg(512), intArg(1)})
	pos4 := b.op("aten.view.default", testSlotMeta("int64", 1, 1, 1, 512), []*pb.OpArg{slotArg(pos), seqArg(intArg(1), intArg(1), intArg(1), intArg(512))})
	cmp := b.op("aten.ge.Tensor", testSlotMeta("bool", 1, 1, 4, 512), []*pb.OpArg{slotArg(cp4), slotArg(pos4)})
	exp := b.op("aten.expand.default", testSlotMeta("bool", 2, 1, 4, 512), []*pb.OpArg{slotArg(cmp), seqArg(intArg(2), intArg(1), intArg(4), intArg(512))})
	out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("float16", 2, 16, 4, 64),
		[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(exp)},
		&pb.NamedOpArg{Name: "scale", Value: noneArg()},
		&pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)},
	)
	gotGE, fusedGE := rewriteDefineFunction(b.build(out), "cuda")
	if fusedGE != 1 || len(gotGE.GetOps()) != 1 {
		t.Fatalf("ge 4D rewrite: fused=%d ops=%d, want 1 and 1", fusedGE, len(gotGE.GetOps()))
	}
	assertGQAAttentionOp(t, gotGE.GetOps()[0], 0, 1, 2, 3, 1.0/math.Sqrt(64))
}

func TestRewriteDefineFunction_GQAAttention_RepeatKVAndPruning(t *testing.T) {
	buildRepeatKV := func(mutateKAfterRepeat, exportMask bool) *pb.DefineFunctionRequest {
		b := newGQAGraphBuilder("decode_repeat_kv")
		q := b.input("bfloat16", 1, 32, 4, 128)
		k := b.input("bfloat16", 1, 4, 2048, 128)
		v := b.input("bfloat16", 1, 4, 2048, 128)
		cp := b.input("int64", 4)
		mask := b.causalMask(cp, 4, 2048)
		kExp := b.repeatKV(k, 1, 4, 8, 2048, 128, "bfloat16", true, false)
		vExp := b.repeatKV(v, 1, 4, 8, 2048, 128, "bfloat16", false, true)
		if mutateKAfterRepeat {
			b.op("aten.zero_.default", testSlotMeta("bfloat16", 1, 4, 2048, 128), []*pb.OpArg{slotArg(k)})
		}
		out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 4, 128),
			[]*pb.OpArg{slotArg(q), slotArg(kExp), slotArg(vExp), slotArg(mask), fltArg(0), boolArg(false)},
			&pb.NamedOpArg{Name: "scale", Value: fltArg(0.125)},
		)
		if exportMask {
			return b.build(out, mask)
		}
		return b.build(out)
	}

	got, fused := rewriteDefineFunction(buildRepeatKV(false, false), "cuda:0")
	if fused != 1 || len(got.GetOps()) != 1 {
		t.Fatalf("repeat_kv: fused=%d len(Ops)=%d, want 1 and 1", fused, len(got.GetOps()))
	}
	assertGQAAttentionOp(t, got.GetOps()[0], 0, 1, 2, 3, 0.125)

	gotShared, fusedShared := rewriteDefineFunction(buildRepeatKV(false, true), "cuda:0")
	if fusedShared != 1 || len(gotShared.GetOps()) != 7 {
		t.Fatalf("shared mask: fused=%d len(Ops)=%d, want 1 and 7", fusedShared, len(gotShared.GetOps()))
	}
	assertGQAAttentionOp(t, gotShared.GetOps()[6], 0, 1, 2, 3, 0.125)

	// Mutating k_cache after repeat_kv must never unwrap back to stale k_cache (slot 1).
	gotMut, fusedMut := rewriteDefineFunction(buildRepeatKV(true, false), "cuda:0")
	if fusedMut == 1 && gotMut.GetOps()[len(gotMut.GetOps())-1].GetArgs()[1].GetValueSlot() == 1 {
		t.Fatalf("unsoundly unwrapped k_cache across intervening zero_ mutation")
	}
}

func TestRewriteDefineFunction_GQAAttention_AcrossKVUpdateBarriers(t *testing.T) {
	buildTwoLayer := func(layer1Indexed bool) *pb.DefineFunctionRequest {
		b := newGQAGraphBuilder("decode_two_layers")
		q0, k0, v0 := b.input("bfloat16", 1, 16, 1, 64), b.input("bfloat16", 1, 4, 1024, 64), b.input("bfloat16", 1, 4, 1024, 64)
		kn0, vn0 := b.input("bfloat16", 1, 4, 1, 64), b.input("bfloat16", 1, 4, 1, 64)
		q1, k1, v1 := b.input("bfloat16", 1, 16, 1, 64), b.input("bfloat16", 1, 4, 1024, 64), b.input("bfloat16", 1, 4, 1024, 64)
		kn1, vn1 := b.input("bfloat16", 1, 4, 1, 64), b.input("bfloat16", 1, 4, 1, 64)
		cp, idxMask := b.input("int64", 1), b.input("bool", 1, 1, 1, 1024)
		mask := b.causalMask(cp, 1, 1024)

		b.op("aten.index_copy_.default", testSlotMeta("bfloat16", 1, 4, 1024, 64), []*pb.OpArg{slotArg(k0), intArg(2), slotArg(cp), slotArg(kn0)})
		b.op("aten.index_copy_.default", testSlotMeta("bfloat16", 1, 4, 1024, 64), []*pb.OpArg{slotArg(v0), intArg(2), slotArg(cp), slotArg(vn0)})
		o0 := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 16, 1, 64),
			[]*pb.OpArg{slotArg(q0), slotArg(k0), slotArg(v0), slotArg(mask)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})

		b.op("aten.index_copy_.default", testSlotMeta("bfloat16", 1, 4, 1024, 64), []*pb.OpArg{slotArg(k1), intArg(2), slotArg(cp), slotArg(kn1)})
		b.op("aten.index_copy_.default", testSlotMeta("bfloat16", 1, 4, 1024, 64), []*pb.OpArg{slotArg(v1), intArg(2), slotArg(cp), slotArg(vn1)})
		m1 := mask
		if layer1Indexed {
			m1 = b.op("aten.bitwise_and.Tensor", testSlotMeta("bool", 1, 1, 1, 1024), []*pb.OpArg{slotArg(mask), slotArg(idxMask)})
		}
		o1 := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 16, 1, 64),
			[]*pb.OpArg{slotArg(q1), slotArg(k1), slotArg(v1), slotArg(m1)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
		return b.build(o0, o1)
	}

	gotBoth, fusedBoth := rewriteDefineFunction(buildTwoLayer(false), "cuda:0")
	wantOps := []string{"aten.index_copy_.default", "aten.index_copy_.default", gqaAttentionWorkerOp, "aten.index_copy_.default", "aten.index_copy_.default", gqaAttentionWorkerOp}
	if fusedBoth != 2 || len(gotBoth.GetOps()) != len(wantOps) {
		t.Fatalf("both layers: fused=%d len(Ops)=%d", fusedBoth, len(gotBoth.GetOps()))
	}
	for i, w := range wantOps {
		if gotBoth.GetOps()[i].GetOp() != w {
			t.Fatalf("op[%d] = %q, want %q", i, gotBoth.GetOps()[i].GetOp(), w)
		}
	}

	gotMixed, fusedMixed := rewriteDefineFunction(buildTwoLayer(true), "cuda:0")
	if fusedMixed != 1 || len(gotMixed.GetOps()) != 13 ||
		gotMixed.GetOps()[8].GetOp() != gqaAttentionWorkerOp ||
		gotMixed.GetOps()[12].GetOp() != "aten.scaled_dot_product_attention.default" {
		t.Fatalf("mixed layers: fused=%d len(Ops)=%d", fusedMixed, len(gotMixed.GetOps()))
	}

	// Intervening RoPE split.Tensor (from chunk(2, dim=-1)) and select.int must not create barriers.
	b := newGQAGraphBuilder("decode_rope_split_and_select")
	qRaw := b.input("bfloat16", 1, 16, 1, 64)
	cos, sin := b.input("bfloat16", 1, 1, 1, 64), b.input("bfloat16", 1, 1, 1, 64)
	kCache, vCache := b.input("bfloat16", 1, 4, 1024, 64), b.input("bfloat16", 1, 4, 1024, 64)
	kNew, vNew := b.input("bfloat16", 1, 4, 1, 64), b.input("bfloat16", 1, 4, 1, 64)
	cp := b.input("int64", 1)
	mask := b.causalMask(cp, 1, 1024)
	halfMeta := testSlotMeta("bfloat16", 1, 16, 1, 32)
	qHalves := b.opMulti("aten.split.Tensor", []*pb.SlotMeta{halfMeta, halfMeta}, []*pb.OpArg{slotArg(qRaw), intArg(32), intArg(-1)})
	negQ2 := b.op("aten.neg.default", halfMeta, []*pb.OpArg{slotArg(qHalves[1])})
	qRot := b.op("aten.cat.default", testSlotMeta("bfloat16", 1, 16, 1, 64), []*pb.OpArg{seqArg(slotArg(negQ2), slotArg(qHalves[0])), intArg(-1)})
	qCos := b.op("aten.mul.Tensor", testSlotMeta("bfloat16", 1, 16, 1, 64), []*pb.OpArg{slotArg(qRaw), slotArg(cos)})
	qSin := b.op("aten.mul.Tensor", testSlotMeta("bfloat16", 1, 16, 1, 64), []*pb.OpArg{slotArg(qRot), slotArg(sin)})
	q := b.op("aten.add.Tensor", testSlotMeta("bfloat16", 1, 16, 1, 64), []*pb.OpArg{slotArg(qCos), slotArg(qSin)})
	_ = b.op("aten.select.int", testSlotMeta("bfloat16", 16, 1, 64), []*pb.OpArg{slotArg(q), intArg(0), intArg(0)})
	b.op("aten.index_copy_.default", testSlotMeta("bfloat16", 1, 4, 1024, 64), []*pb.OpArg{slotArg(kCache), intArg(2), slotArg(cp), slotArg(kNew)})
	b.op("aten.index_copy_.default", testSlotMeta("bfloat16", 1, 4, 1024, 64), []*pb.OpArg{slotArg(vCache), intArg(2), slotArg(cp), slotArg(vNew)})
	attnOut := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 16, 1, 64),
		[]*pb.OpArg{slotArg(q), slotArg(kCache), slotArg(vCache), slotArg(mask)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
	last := b.op("aten.select.int", testSlotMeta("bfloat16", 1, 16, 64), []*pb.OpArg{slotArg(attnOut), intArg(2), intArg(-1)})
	top := b.op("aten.argmax.default", testSlotMeta("int64", 1, 16), []*pb.OpArg{slotArg(last), intArg(-1)})

	gotRoPE, fusedRoPE := rewriteDefineFunction(b.build(top), "cuda:0")
	if fusedRoPE != 1 {
		t.Fatalf("rope split+select: fused=%d ops=%v, want 1", fusedRoPE, gotRoPE.GetOps())
	}
	var gqaCount int
	for _, op := range gotRoPE.GetOps() {
		if op.GetOp() == gqaAttentionWorkerOp {
			gqaCount++
		}
		if op.GetOp() == "aten.scaled_dot_product_attention.default" {
			t.Fatalf("unexpected unrewritten SDPA in %v", gotRoPE.GetOps())
		}
	}
	if gqaCount != 1 {
		t.Fatalf("gqa_attention count = %d, want 1", gqaCount)
	}
}

func TestRewriteDefineFunction_GQAAttention_SoundRejections(t *testing.T) {
	cases := []struct {
		name   string
		device string
		build  func() *pb.DefineFunctionRequest
	}{
		{"cpu target unsupported in catalog", "cpu", func() *pb.DefineFunctionRequest { return baseNativeGQAReq(1, 32, 4, 1, 2048, 128) }},
		{"tpu target unsupported in catalog", "xla:0", func() *pb.DefineFunctionRequest { return baseNativeGQAReq(1, 32, 4, 1, 2048, 128) }},
		{"M exceeds GQA_ATTENTION_MAX_ROWS", "cuda:0", func() *pb.DefineFunctionRequest { return baseNativeGQAReq(1, 32, 4, 9, 2048, 128) }},
		{"B*M exceeds GQA_ATTENTION_MAX_ROWS", "cuda:0", func() *pb.DefineFunctionRequest { return baseNativeGQAReq(4, 32, 4, 3, 2048, 128) }},
		{"head_dim exceeds 256", "cuda:0", func() *pb.DefineFunctionRequest { return baseNativeGQAReq(1, 32, 4, 1, 2048, 257) }},
		{"Hq not divisible by Hkv", "cuda:0", func() *pb.DefineFunctionRequest { return baseNativeGQAReq(1, 10, 4, 1, 2048, 64) }},
		{"enable_gqa false with Hq != Hkv", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.Ops[6].Kwargs[3].Value = boolArg(false)
			return r
		}},
		{"dropout_p > 0", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.Ops[6].Kwargs[1].Value = fltArg(0.1)
			return r
		}},
		{"is_causal true", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.Ops[6].Kwargs[2].Value = boolArg(true)
			return r
		}},
		{"attn_mask None", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.Ops[6].Kwargs[0].Value = noneArg()
			return r
		}},
		{"non-positive scale", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.Ops[6].Kwargs = append(r.Ops[6].Kwargs, &pb.NamedOpArg{Name: "scale", Value: fltArg(0.0)})
			return r
		}},
		{"mismatched k_cache dtype", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.SlotMeta[1].Dtype = "float32"
			return r
		}},
		{"unsupported float64 dtype", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			for _, idx := range []int{0, 1, 2, 10} {
				r.SlotMeta[idx].Dtype = "float64"
			}
			return r
		}},
		{"left-padded mask AND-ed into causal mask", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("left_padded")
			q, k, v := b.input("bfloat16", 1, 32, 1, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128)
			cp, pad := b.input("int64", 1), b.input("bool", 1, 1, 1, 2048)
			comb := b.op("aten.bitwise_and.Tensor", testSlotMeta("bool", 1, 1, 1, 2048), []*pb.OpArg{slotArg(b.causalMask(cp, 1, 2048)), slotArg(pad)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 1, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(comb)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"safe_mask bitwise_or combined with causal mask", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("safe_mask")
			q, k, v, cp := b.input("bfloat16", 1, 32, 1, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("int64", 1)
			m := b.causalMask(cp, 1, 2048)
			comb := b.op("aten.bitwise_or.Tensor", testSlotMeta("bool", 1, 1, 1, 2048), []*pb.OpArg{slotArg(m), slotArg(m)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 1, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(comb)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"strict less-than mask", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.Ops[3].Op = "aten.lt.Tensor"
			return r
		}},
		{"reversed comparison cp <= arange", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 2, 2048, 128)
			r.Ops[3].Args = []*pb.OpArg{slotArg(6), slotArg(5)}
			return r
		}},
		{"arange non-zero start", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.Ops[0] = &pb.FunctionOp{Op: "aten.arange.start", Args: []*pb.OpArg{intArg(1), intArg(2049)}}
			return r
		}},
		{"arange non-unit step", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.Ops[0] = &pb.FunctionOp{Op: "aten.arange.start_step", Args: []*pb.OpArg{intArg(0), intArg(4096), intArg(2)}}
			return r
		}},
		{"arange float end", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.Ops[0].Args = []*pb.OpArg{fltArg(2048.0)}
			return r
		}},
		{"arange narrowed from int64 to int32", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("narrow_arange")
			q, k, v, cp := b.input("bfloat16", 1, 32, 1, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("int32", 1)
			pos64 := b.op("aten.arange.default", testSlotMeta("int64", 2048), []*pb.OpArg{intArg(2048)})
			pos32 := b.op("aten.to.dtype", testSlotMeta("int32", 2048), []*pb.OpArg{slotArg(pos64)}, &pb.NamedOpArg{Name: "dtype", Value: dtArg("int32")})
			pos2 := b.op("aten.unsqueeze.default", testSlotMeta("int32", 1, 2048), []*pb.OpArg{slotArg(pos32), intArg(0)})
			cp2 := b.op("aten.unsqueeze.default", testSlotMeta("int32", 1, 1), []*pb.OpArg{slotArg(cp), intArg(1)})
			m2 := b.op("aten.le.Tensor", testSlotMeta("bool", 1, 2048), []*pb.OpArg{slotArg(pos2), slotArg(cp2)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 1, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(m2)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"cache_position rank-2", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("rank2_cp")
			q, k, v, cp := b.input("bfloat16", 1, 32, 2, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("int64", 1, 2)
			pos := b.op("aten.arange.default", testSlotMeta("int64", 2048), []*pb.OpArg{intArg(2048)})
			pos2 := b.op("aten.unsqueeze.default", testSlotMeta("int64", 1, 2048), []*pb.OpArg{slotArg(pos), intArg(0)})
			cp3 := b.op("aten.unsqueeze.default", testSlotMeta("int64", 1, 2, 1), []*pb.OpArg{slotArg(cp), intArg(2)})
			m3 := b.op("aten.le.Tensor", testSlotMeta("bool", 1, 2, 2048), []*pb.OpArg{slotArg(pos2), slotArg(cp3)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 2, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(m3)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"cache_position float32 dtype", "cuda:0", func() *pb.DefineFunctionRequest {
			r := baseNativeGQAReq(1, 32, 4, 1, 2048, 128)
			r.SlotMeta[3].Dtype, r.SlotMeta[6].Dtype = "float32", "float32"
			return r
		}},
		{"intervening mutation to cache_position", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("mut_cp")
			q, k, v, cp := b.input("bfloat16", 1, 32, 1, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("int64", 1)
			m := b.causalMask(cp, 1, 2048)
			b.op("aten.copy_.default", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(cp), slotArg(cp)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 1, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(m)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"cache_position from impure copy_ of input mutated before sdpa", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("impure_cp_input")
			q, k, v := b.input("bfloat16", 1, 32, 1, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128)
			inCP, pos1, pos2 := b.input("int64", 1), b.input("int64", 1), b.input("int64", 1)
			cp1 := b.op("aten.copy_.default", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(inCP), slotArg(pos1)})
			m := b.causalMask(cp1, 1, 2048)
			b.op("aten.copy_.default", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(inCP), slotArg(pos2)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 1, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(m)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"cache_position from impure copy_ of pure buffer mutated before sdpa", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("impure_cp_buf")
			q, k, v := b.input("bfloat16", 1, 32, 1, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128)
			pos1, pos2 := b.input("int64", 1), b.input("int64", 1)
			buf := b.op("aten.arange.default", testSlotMeta("int64", 1), []*pb.OpArg{intArg(1)})
			cp1 := b.op("aten.copy_.default", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(buf), slotArg(pos1)})
			m := b.causalMask(cp1, 1, 2048)
			b.op("aten.copy_.default", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(buf), slotArg(pos2)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 1, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(m)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"intervening mutation to mask", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("mut_mask")
			q, k, v, cp := b.input("bfloat16", 1, 32, 1, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("int64", 1)
			m := b.causalMask(cp, 1, 2048)
			b.op("aten.fill_.Scalar", testSlotMeta("bool", 1, 1, 1, 2048), []*pb.OpArg{slotArg(m), boolArg(true)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 1, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(m)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"intervening mutation to select.int view of cache_position", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("mut_cp_select_view")
			q, k, v, cp := b.input("bfloat16", 1, 32, 1, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("int64", 1)
			m := b.causalMask(cp, 1, 2048)
			cpView := b.op("aten.select.int", testSlotMeta("int64"), []*pb.OpArg{slotArg(cp), intArg(0), intArg(0)})
			b.op("aten.fill_.Scalar", testSlotMeta("int64"), []*pb.OpArg{slotArg(cpView), intArg(0)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 1, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(m)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"intervening mutation to split.Tensor view of cache_position", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("mut_cp_split_view")
			q, k, v, cp := b.input("bfloat16", 1, 32, 2, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("int64", 2)
			m := b.causalMask(cp, 2, 2048)
			cpParts := b.opMulti("aten.split.Tensor", []*pb.SlotMeta{testSlotMeta("int64", 1), testSlotMeta("int64", 1)}, []*pb.OpArg{slotArg(cp), intArg(1), intArg(0)})
			b.op("aten.fill_.Scalar", testSlotMeta("int64", 1), []*pb.OpArg{slotArg(cpParts[1]), intArg(0)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 2, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(m)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"intervening mutation to split.Tensor view of mask", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("mut_mask_split_view")
			q, k, v, cp := b.input("bfloat16", 1, 32, 1, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("int64", 1)
			m := b.causalMask(cp, 1, 2048)
			half := testSlotMeta("bool", 1, 1, 1, 1024)
			mParts := b.opMulti("aten.split.Tensor", []*pb.SlotMeta{half, half}, []*pb.OpArg{slotArg(m), intArg(1024), intArg(-1)})
			b.op("aten.fill_.Scalar", half, []*pb.OpArg{slotArg(mParts[1]), boolArg(true)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 1, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(m)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
		{"intervening unknown op between mask and sdpa", "cuda:0", func() *pb.DefineFunctionRequest {
			b := newGQAGraphBuilder("unknown_barrier")
			q, k, v, cp := b.input("bfloat16", 1, 32, 1, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("bfloat16", 1, 4, 2048, 128), b.input("int64", 1)
			m := b.causalMask(cp, 1, 2048)
			b.op("aten.mystery_op.default", testSlotMeta("bfloat16", 1, 4, 2048, 128), []*pb.OpArg{slotArg(k)})
			out := b.op("aten.scaled_dot_product_attention.default", testSlotMeta("bfloat16", 1, 32, 1, 128),
				[]*pb.OpArg{slotArg(q), slotArg(k), slotArg(v), slotArg(m)}, &pb.NamedOpArg{Name: "enable_gqa", Value: boolArg(true)})
			return b.build(out)
		}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := tc.build()
			before := proto.CloneOf(req)
			got, fused := rewriteDefineFunction(req, tc.device)
			if fused != 0 || got != req || !proto.Equal(got, before) {
				t.Fatalf("expected no rewrite, got fused=%d ops=%v", fused, got.GetOps())
			}
		})
	}
}
