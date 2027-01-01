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

func slotArg(s uint32) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_ValueSlot{ValueSlot: s}} }
func intArg(v int64) *pb.OpArg   { return &pb.OpArg{Kind: &pb.OpArg_IntVal{IntVal: v}} }
func fltArg(v float64) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_FloatVal{FloatVal: v}} }
func seqArg(items ...*pb.OpArg) *pb.OpArg {
	return &pb.OpArg{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: items}}}
}

func baseAddRMSNormReq() *pb.DefineFunctionRequest {
	tMeta := func() *pb.SlotMeta { return &pb.SlotMeta{Shape: []int64{2, 4}, Dtype: "bfloat16"} }
	return &pb.DefineFunctionRequest{
		SessionId: "s1",
		Name:      "residual_norm",
		NumInputs: 3, // 0: x, 1: residual, 2: weight
		Ops: []*pb.FunctionOp{
			{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
			{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), fltArg(1e-6)}},
			{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(4), slotArg(3)}},
		},
		OutputSlots: []uint32{4, 3, 5},
		SlotMeta: []*pb.SlotMeta{
			tMeta(), tMeta(), {Shape: []int64{4}, Dtype: "bfloat16"},
			tMeta(), tMeta(), tMeta(),
		},
	}
}

func TestRewriteDefineFunction_FusedAddRMSNorm(t *testing.T) {
	orig := baseAddRMSNormReq()
	snapshot := proto.CloneOf(orig)

	got, fused := rewriteDefineFunction(orig, "cuda:0")
	if fused != 1 {
		t.Fatalf("fused = %d, want 1", fused)
	}
	if !proto.Equal(orig, snapshot) {
		t.Fatalf("rewriteDefineFunction mutated caller request")
	}
	if len(got.GetOps()) != 2 {
		t.Fatalf("len(ops) = %d, want 2", len(got.GetOps()))
	}
	op0 := got.GetOps()[0]
	if op0.GetOp() != fusedAddRMSNormWorkerOp || op0.GetUnpackOutputs() != 2 || len(op0.GetArgs()) != 4 {
		t.Fatalf("op[0] = %+v, want fused_add_rmsnorm with unpack_outputs=2 and 4 args", op0)
	}
	if op0.GetArgs()[0].GetValueSlot() != 0 || op0.GetArgs()[1].GetValueSlot() != 1 ||
		op0.GetArgs()[2].GetValueSlot() != 2 || op0.GetArgs()[3].GetFloatVal() != 1e-6 {
		t.Fatalf("op[0].Args = %+v, want [0, 1, 2, 1e-6]", op0.GetArgs())
	}
	// Downstream mul must reference new normed (slot 3) and hidden (slot 4).
	op1 := got.GetOps()[1]
	if op1.GetArgs()[0].GetValueSlot() != 3 || op1.GetArgs()[1].GetValueSlot() != 4 {
		t.Fatalf("op[1].Args = %+v, want [3, 4]", op1.GetArgs())
	}
	if !slices.Equal(got.GetOutputSlots(), []uint32{3, 4, 5}) || len(got.GetSlotMeta()) != 6 {
		t.Fatalf("OutputSlots=%v len(SlotMeta)=%d, want [3 4 5] and 6", got.GetOutputSlots(), len(got.GetSlotMeta()))
	}

	// Intervening pure op reading hidden, explicit alpha=1, and RMSNorm kwargs still fuse soundly.
	tMeta := func() *pb.SlotMeta { return &pb.SlotMeta{Shape: []int64{2, 4}, Dtype: "float32"} }
	withPure := &pb.DefineFunctionRequest{
		NumInputs: 3,
		Ops: []*pb.FunctionOp{
			{
				Op:     "aten.add.Tensor",
				Args:   []*pb.OpArg{slotArg(0), slotArg(1)},
				Kwargs: []*pb.NamedOpArg{{Name: "alpha", Value: intArg(1)}},
			},
			{Op: "aten.mul.Scalar", Args: []*pb.OpArg{slotArg(3), fltArg(2.0)}},
			{
				Op:     "aten.rms_norm.default",
				Args:   []*pb.OpArg{slotArg(3), seqArg(intArg(4))},
				Kwargs: []*pb.NamedOpArg{{Name: "weight", Value: slotArg(2)}, {Name: "eps", Value: fltArg(1e-5)}},
			},
		},
		OutputSlots: []uint32{5, 4},
		SlotMeta:    []*pb.SlotMeta{tMeta(), tMeta(), {Shape: []int64{4}, Dtype: "float32"}, tMeta(), tMeta(), tMeta()},
	}
	gotPure, fusedPure := rewriteDefineFunction(withPure, "cuda")
	if fusedPure != 1 || len(gotPure.GetOps()) != 2 || gotPure.GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp ||
		gotPure.GetOps()[1].GetOp() != "aten.mul.Scalar" || gotPure.GetOps()[1].GetArgs()[0].GetValueSlot() != 4 ||
		!slices.Equal(gotPure.GetOutputSlots(), []uint32{3, 5}) {
		t.Fatalf("pure intervening rewrite = (%+v, %d), unexpected result", gotPure, fusedPure)
	}
}

func TestRewriteDefineFunction_SoundRejections(t *testing.T) {
	cases := []struct {
		name   string
		device string
		mutate func(*pb.DefineFunctionRequest)
	}{
		{"cpu unsupported in catalog", "cpu", func(*pb.DefineFunctionRequest) {}},
		{"tpu unsupported in catalog", "xla:0", func(*pb.DefineFunctionRequest) {}},
		{"empty device", "", func(*pb.DefineFunctionRequest) {}},
		{"missing slot_meta", "cuda:0", func(r *pb.DefineFunctionRequest) { r.SlotMeta = nil }},
		{"wrong slot_meta length", "cuda:0", func(r *pb.DefineFunctionRequest) { r.SlotMeta = r.SlotMeta[:3] }},
		{"huge num_inputs bounded", "cuda:0", func(r *pb.DefineFunctionRequest) { r.NumInputs = math.MaxUint32 }},
		{"huge unpack_outputs bounded", "cuda:0", func(r *pb.DefineFunctionRequest) { r.Ops[0].UnpackOutputs = math.MaxUint32 }},
		{"broadcast shape mismatch", "cuda:0", func(r *pb.DefineFunctionRequest) { r.SlotMeta[1].Shape = []int64{1, 4} }},
		{"mixed dtype add", "cuda:0", func(r *pb.DefineFunctionRequest) { r.SlotMeta[1].Dtype = "float32" }},
		{"mixed dtype weight", "cuda:0", func(r *pb.DefineFunctionRequest) { r.SlotMeta[2].Dtype = "float32" }},
		{"unsupported float64 dtype", "cuda:0", func(r *pb.DefineFunctionRequest) {
			for _, m := range r.SlotMeta {
				m.Dtype = "float64"
			}
		}},
		{"alpha not 1", "cuda:0", func(r *pb.DefineFunctionRequest) {
			r.Ops[0].Kwargs = []*pb.NamedOpArg{{Name: "alpha", Value: intArg(2)}}
		}},
		{"extra add kwarg", "cuda:0", func(r *pb.DefineFunctionRequest) {
			r.Ops[0].Kwargs = []*pb.NamedOpArg{{Name: "extra", Value: intArg(1)}}
		}},
		{"extra rms_norm kwarg", "cuda:0", func(r *pb.DefineFunctionRequest) {
			r.Ops[1].Kwargs = []*pb.NamedOpArg{{Name: "extra", Value: intArg(1)}}
		}},
		{"omitted eps", "cuda:0", func(r *pb.DefineFunctionRequest) { r.Ops[1].Args = r.Ops[1].Args[:3] }},
		{"negative eps", "cuda:0", func(r *pb.DefineFunctionRequest) { r.Ops[1].Args[3] = fltArg(-1e-6) }},
		{"multi-dim normalized_shape", "cuda:0", func(r *pb.DefineFunctionRequest) {
			r.Ops[1].Args[1] = seqArg(intArg(2), intArg(4))
		}},
		{"intervening in-place mutation", "cuda:0", func(r *pb.DefineFunctionRequest) {
			r.Ops = []*pb.FunctionOp{
				r.Ops[0],
				{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(3), slotArg(0)}},
				{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), fltArg(1e-6)}},
			}
			r.OutputSlots = []uint32{5}
		}},
		{"intervening unknown op", "cuda:0", func(r *pb.DefineFunctionRequest) {
			r.Ops = []*pb.FunctionOp{
				r.Ops[0],
				{Op: "aten.mystery_op.default", Args: []*pb.OpArg{slotArg(3)}},
				{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), fltArg(1e-6)}},
			}
			r.OutputSlots = []uint32{5}
		}},
		{"intervening pure op with out kwarg", "cuda:0", func(r *pb.DefineFunctionRequest) {
			r.Ops = []*pb.FunctionOp{
				r.Ops[0],
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}, Kwargs: []*pb.NamedOpArg{{Name: "out", Value: slotArg(3)}}},
				{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), fltArg(1e-6)}},
			}
			r.OutputSlots = []uint32{5}
		}},
		{"intervening forward reference to norm output", "cuda:0", func(r *pb.DefineFunctionRequest) {
			r.Ops = []*pb.FunctionOp{
				r.Ops[0],
				{Op: "aten.mul.Scalar", Args: []*pb.OpArg{slotArg(5), fltArg(2.0)}},
				{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), fltArg(1e-6)}},
			}
			r.OutputSlots = []uint32{5, 4}
		}},
		{"duplicate rms_norm kwarg with unset value", "cuda:0", func(r *pb.DefineFunctionRequest) {
			r.Ops[1].Args = r.Ops[1].Args[:3]
			r.Ops[1].Kwargs = []*pb.NamedOpArg{{Name: "eps"}, {Name: "eps", Value: fltArg(1e-6)}}
		}},
		{"positional nil collides with rms_norm kwarg", "cuda:0", func(r *pb.DefineFunctionRequest) {
			r.Ops[1].Args = []*pb.OpArg{slotArg(3), seqArg(intArg(4)), nil, fltArg(1e-6)}
			r.Ops[1].Kwargs = []*pb.NamedOpArg{{Name: "weight", Value: slotArg(2)}}
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := baseAddRMSNormReq()
			tc.mutate(req)
			before := proto.CloneOf(req)
			got, fused := rewriteDefineFunction(req, tc.device)
			if fused != 0 || got != req || !proto.Equal(got, before) {
				t.Fatalf("expected no rewrite, got fused=%d ops=%v", fused, got.GetOps())
			}
		})
	}
}

func TestRewriteDefineFunction_LinearOnLargePureGraph(t *testing.T) {
	const numAdds = 10000
	tMeta := &pb.SlotMeta{Shape: []int64{2, 4}, Dtype: "bfloat16"}
	ops := make([]*pb.FunctionOp, numAdds)
	slotMeta := make([]*pb.SlotMeta, 2+numAdds)
	slotMeta[0], slotMeta[1] = tMeta, tMeta
	for i := range numAdds {
		ops[i] = &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}
		slotMeta[2+i] = tMeta
	}
	req := &pb.DefineFunctionRequest{
		NumInputs:   2,
		Ops:         ops,
		OutputSlots: []uint32{uint32(1 + numAdds)},
		SlotMeta:    slotMeta,
	}
	got, fused := rewriteDefineFunction(req, "cuda:0")
	if fused != 0 || got != req {
		t.Fatalf("expected no rewrite on add-only graph, got fused=%d", fused)
	}
}

func TestTensorWorker_DefineFunctionFusionForwarding(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})
	routerSrv := NewServer(nil, "", "", "")
	routerSrv.UseLocalAgent(agentAddr)
	client := startRouterGRPC(t, routerSrv)

	cudaSess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession(cuda): %v", err)
	}
	cpuSess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cpu"})
	if err != nil {
		t.Fatalf("CreateSession(cpu): %v", err)
	}

	typedReq := baseAddRMSNormReq()
	typedReq.SessionId = cudaSess.GetSessionId()
	if _, err := client.DefineFunction(ctx, typedReq); err != nil {
		t.Fatalf("DefineFunction(cuda typed): %v", err)
	}
	untypedReq := baseAddRMSNormReq()
	untypedReq.SessionId = cudaSess.GetSessionId()
	untypedReq.SlotMeta = nil
	if _, err := client.DefineFunction(ctx, untypedReq); err != nil {
		t.Fatalf("DefineFunction(cuda untyped): %v", err)
	}
	cpuReq := baseAddRMSNormReq()
	cpuReq.SessionId = cpuSess.GetSessionId()
	if _, err := client.DefineFunction(ctx, cpuReq); err != nil {
		t.Fatalf("DefineFunction(cpu typed): %v", err)
	}

	worker.mu.Lock()
	reqs := append([]*pb.DefineFunctionRequest(nil), worker.definedReqs...)
	worker.mu.Unlock()
	if len(reqs) != 3 {
		t.Fatalf("forwarded %d DefineFunction calls, want 3", len(reqs))
	}
	if len(reqs[0].GetOps()) != 2 || reqs[0].GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp {
		t.Fatalf("cuda typed ops = %v, want fused %s", reqs[0].GetOps(), fusedAddRMSNormWorkerOp)
	}
	if len(reqs[1].GetOps()) != 3 || reqs[1].GetOps()[0].GetOp() != "aten.add.Tensor" {
		t.Fatalf("cuda untyped ops = %v, want untouched aten.add.Tensor", reqs[1].GetOps())
	}
	if len(reqs[2].GetOps()) != 3 || reqs[2].GetOps()[0].GetOp() != "aten.add.Tensor" {
		t.Fatalf("cpu typed ops = %v, want untouched aten.add.Tensor", reqs[2].GetOps())
	}
}

func TestRewriteDefineFunction_PreservesProvenance(t *testing.T) {
	prov := &pb.FunctionProvenance{
		ModulePaths:     []string{"layers.0", "layers.0.post_norm", "layers.0.mlp"},
		ModuleTypes:     []string{"DecoderLayer", "RMSNorm", "MLP"},
		SourceLocations: []string{"model.py:10", "model.py:11", "model.py:12"},
		Modules: []*pb.ModuleScope{
			{ParentId: 0, PathId: 1, TypeId: 1},
			{ParentId: 1, PathId: 2, TypeId: 2},
			{ParentId: 1, PathId: 3, TypeId: 3},
		},
		Entries: []*pb.OpProvenance{
			{ModuleId: 1, SourceId: 1},
			{ModuleId: 2, SourceId: 2},
			{ModuleId: 3, SourceId: 3},
		},
	}

	req := baseAddRMSNormReq()
	req.Provenance = proto.CloneOf(prov)
	req.Ops[0].ProvenanceId = 1 // aten.add.Tensor
	req.Ops[1].ProvenanceId = 2 // aten.rms_norm.default
	req.Ops[2].ProvenanceId = 3 // downstream aten.add.Tensor
	orig := proto.CloneOf(req)

	got, fused := rewriteDefineFunction(req, "cuda:0")
	if fused != 1 {
		t.Fatalf("fused = %d, want 1", fused)
	}
	if !proto.Equal(req, orig) {
		t.Fatalf("rewriteDefineFunction mutated caller request")
	}
	if !proto.Equal(got.GetProvenance(), prov) {
		t.Fatalf("provenance table not preserved: got %v, want %v", got.GetProvenance(), prov)
	}
	if got.GetOps()[0].GetProvenanceId() != 2 {
		t.Fatalf("fused op provenance_id = %d, want 2 (from rms_norm)", got.GetOps()[0].GetProvenanceId())
	}
	if got.GetOps()[1].GetProvenanceId() != 3 {
		t.Fatalf("downstream op provenance_id = %d, want 3", got.GetOps()[1].GetProvenanceId())
	}

	// When rms_norm has unset provenance_id, fused op falls back to add's provenance_id.
	fallbackReq := baseAddRMSNormReq()
	fallbackReq.Provenance = proto.CloneOf(prov)
	fallbackReq.Ops[0].ProvenanceId = 1
	fallbackReq.Ops[1].ProvenanceId = 0
	fallbackReq.Ops[2].ProvenanceId = 3
	gotFallback, fusedFallback := rewriteDefineFunction(fallbackReq, "cuda:0")
	if fusedFallback != 1 || gotFallback.GetOps()[0].GetProvenanceId() != 1 {
		t.Fatalf("fallback fused=%d prov=%d, want fused=1 prov=1", fusedFallback, gotFallback.GetOps()[0].GetProvenanceId())
	}

	// Out-of-range provenance skips fusion so TensorWorker rejects it cleanly.
	badReq := baseAddRMSNormReq()
	badReq.Provenance = proto.CloneOf(prov)
	badReq.Ops[0].ProvenanceId = 99
	if gotBad, fusedBad := rewriteDefineFunction(badReq, "cuda:0"); fusedBad != 0 || gotBad != badReq {
		t.Fatalf("invalid provenance fused=%d, want 0 and untouched request", fusedBad)
	}
}

func TestRewriteDefineFunction_PreservesCompileMode(t *testing.T) {
	req := baseAddRMSNormReq()
	req.Compile = true
	req.CompileMode = "reduce-overhead"
	orig := proto.CloneOf(req)

	got, fused := rewriteDefineFunction(req, "cuda:0")
	if fused != 1 {
		t.Fatalf("fused = %d, want 1", fused)
	}
	if !proto.Equal(req, orig) {
		t.Fatalf("rewriteDefineFunction mutated caller request")
	}
	if got.GetCompileMode() != "reduce-overhead" {
		t.Fatalf("CompileMode = %q, want %q", got.GetCompileMode(), "reduce-overhead")
	}
}

func TestRewriteDefineFunction_BoundInputHandles(t *testing.T) {
	// Move the RMSNorm weight (slot 2) from a dynamic input to a bound input handle:
	// NumInputs=2 (slots 0..1 dynamic), BoundInputHandles=[42] (slot 2 bound),
	// op outputs start at slot 3.
	req := baseAddRMSNormReq()
	req.NumInputs = 2
	req.BoundInputHandles = []uint64{42}
	req.BoundInputTiers = []pb.BoundWeightTier{pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM}
	orig := proto.CloneOf(req)

	got, fused := rewriteDefineFunction(req, "cuda:0")
	if fused != 1 {
		t.Fatalf("fused = %d, want 1", fused)
	}
	if !proto.Equal(req, orig) {
		t.Fatalf("rewriteDefineFunction mutated caller request")
	}
	if got.GetNumInputs() != 2 {
		t.Fatalf("NumInputs = %d, want 2", got.GetNumInputs())
	}
	if !slices.Equal(got.GetBoundInputHandles(), []uint64{42}) {
		t.Fatalf("BoundInputHandles = %v, want [42]", got.GetBoundInputHandles())
	}
	if !slices.Equal(got.GetBoundInputTiers(), []pb.BoundWeightTier{pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM}) {
		t.Fatalf("BoundInputTiers = %v, want [HOST_RAM]", got.GetBoundInputTiers())
	}
	if len(got.GetOps()) != 2 || got.GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp {
		t.Fatalf("ops = %v, want fused %s + downstream add", got.GetOps(), fusedAddRMSNormWorkerOp)
	}
	// Fused op weight arg remains slot 2 (bound slot); output slots are remapped cleanly.
	if wSlot := got.GetOps()[0].GetArgs()[2].GetValueSlot(); wSlot != 2 {
		t.Fatalf("fused weight slot = %d, want 2", wSlot)
	}
	if !slices.Equal(got.GetOutputSlots(), []uint32{3, 4, 5}) {
		t.Fatalf("output_slots = %v, want [3 4 5]", got.GetOutputSlots())
	}
	if len(got.GetSlotMeta()) != 6 {
		t.Fatalf("len(slot_meta) = %d, want 6 (2 dynamic + 1 bound + 3 op slots)", len(got.GetSlotMeta()))
	}

	// Mutating the returned bound slices must not mutate the caller's request.
	got.BoundInputHandles[0] = 99
	got.BoundInputTiers[0] = pb.BoundWeightTier_BOUND_WEIGHT_TIER_DEVICE
	if req.GetBoundInputHandles()[0] != 42 || req.GetBoundInputTiers()[0] != pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM {
		t.Fatalf("BoundInputHandles or BoundInputTiers aliased caller slice")
	}

	// Zero bound handle skips fusion so TensorWorker rejects it with INVALID_ARGUMENT.
	zeroReq := baseAddRMSNormReq()
	zeroReq.NumInputs = 2
	zeroReq.BoundInputHandles = []uint64{0}
	if gotZero, fusedZero := rewriteDefineFunction(zeroReq, "cuda:0"); fusedZero != 0 || gotZero != zeroReq {
		t.Fatalf("zero bound handle fused=%d, want 0 and untouched request", fusedZero)
	}

	// SlotMeta missing the bound input slot must fail newSSAGraph and skip fusion.
	shortMetaReq := baseAddRMSNormReq()
	shortMetaReq.NumInputs = 2
	shortMetaReq.BoundInputHandles = []uint64{42, 43}
	if gotShort, fusedShort := rewriteDefineFunction(shortMetaReq, "cuda:0"); fusedShort != 0 || gotShort != shortMetaReq {
		t.Fatalf("short slot_meta with bound handles fused=%d, want 0 and untouched request", fusedShort)
	}
}

func dtypeArg(v string) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: v}} }

type fnGraphBuilder struct {
	req *pb.DefineFunctionRequest
}

func newFnGraph(name string, inputs ...*pb.SlotMeta) *fnGraphBuilder {
	return &fnGraphBuilder{
		req: &pb.DefineFunctionRequest{
			SessionId: "s1",
			Name:      name,
			NumInputs: uint32(len(inputs)),
			SlotMeta:  append([]*pb.SlotMeta(nil), inputs...),
		},
	}
}

func (b *fnGraphBuilder) addOp(op *pb.FunctionOp, metas ...*pb.SlotMeta) uint32 {
	start := uint32(len(b.req.SlotMeta))
	b.req.Ops = append(b.req.Ops, op)
	b.req.SlotMeta = append(b.req.SlotMeta, metas...)
	return start
}

func addQKRopeBranch(b *fnGraphBuilder, xSlot, wSlot, cosView, sinView uint32, dtype string, bsz, seq, heads, dim int64, eps float64, normProv, addProv uint32) (normOut, ropeOut uint32) {
	half := dim / 2
	fullMeta := func() *pb.SlotMeta { return testSlotMeta(dtype, bsz, seq, heads, dim) }
	halfMeta := func() *pb.SlotMeta { return testSlotMeta(dtype, bsz, seq, heads, half) }
	normOut = b.addOp(&pb.FunctionOp{
		Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(xSlot), seqArg(intArg(dim)), slotArg(wSlot), fltArg(eps)},
		ProvenanceId: normProv,
	}, fullMeta())
	hi := b.addOp(&pb.FunctionOp{
		Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(normOut), intArg(-1), intArg(half), intArg(math.MaxInt64), intArg(1)},
	}, halfMeta())
	negHi := b.addOp(&pb.FunctionOp{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(hi)}}, halfMeta())
	lo := b.addOp(&pb.FunctionOp{
		Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(normOut), intArg(3), intArg(0), intArg(half)},
	}, halfMeta())
	rot := b.addOp(&pb.FunctionOp{
		Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(negHi), slotArg(lo)), intArg(-1)},
	}, fullMeta())
	mCos := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(normOut), slotArg(cosView)}}, fullMeta())
	mSin := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(rot), slotArg(sinView)}}, fullMeta())
	ropeOut = b.addOp(&pb.FunctionOp{
		Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(mCos), slotArg(mSin)}, ProvenanceId: addProv,
	}, fullMeta())
	return normOut, ropeOut
}

func baseQKNormRopeReq() *pb.DefineFunctionRequest {
	const (
		bsz, seq, hq, hkv, d = 2, 4, 8, 2, 64
		dt                   = "bfloat16"
	)
	b := newFnGraph("qk_norm_rope",
		testSlotMeta(dt, bsz, seq, hq, d),  // 0: q
		testSlotMeta(dt, bsz, seq, hkv, d), // 1: k
		testSlotMeta(dt, d),                // 2: q_w
		testSlotMeta(dt, d),                // 3: k_w
		testSlotMeta(dt, 1, seq, d),        // 4: cos
		testSlotMeta(dt, 1, seq, d),        // 5: sin
	)
	cosU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(4), intArg(-2)}}, testSlotMeta(dt, 1, seq, 1, d))
	sinU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(5), intArg(-2)}}, testSlotMeta(dt, 1, seq, 1, d))
	_, qOut := addQKRopeBranch(b, 0, 2, cosU, sinU, dt, bsz, seq, hq, d, 1e-6, 0, 0)
	_, kOut := addQKRopeBranch(b, 1, 3, cosU, sinU, dt, bsz, seq, hkv, d, 1e-6, 0, 0)
	b.req.OutputSlots = []uint32{qOut, kOut}
	return b.req
}

func testProvenance() *pb.FunctionProvenance {
	return &pb.FunctionProvenance{
		ModulePaths:     []string{"layers.0"},
		ModuleTypes:     []string{"DecoderLayer"},
		SourceLocations: []string{"model.py:10"},
		Modules:         []*pb.ModuleScope{{ParentId: 0, PathId: 1, TypeId: 1}},
		Entries:         []*pb.OpProvenance{{ModuleId: 1, SourceId: 1}, {ModuleId: 1, SourceId: 1}, {ModuleId: 1, SourceId: 1}},
	}
}

func TestRewriteDefineFunction_FusedQKNormRope(t *testing.T) {
	req := baseQKNormRopeReq()
	req.Compile = true
	req.CompileMode = "reduce-overhead"
	req.Provenance = testProvenance()
	req.Ops[2].ProvenanceId, req.Ops[9].ProvenanceId, req.Ops[17].ProvenanceId = 1, 2, 3
	orig := proto.CloneOf(req)

	got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
	if len(summary) != 1 || summary[0].GetRule() != fusedQKNormRopeRuleName || summary[0].GetAppliedCount() != 1 ||
		!proto.Equal(req, orig) || len(got.GetOps()) != 1 {
		t.Fatalf("summary=%v len(ops)=%d mutated=%v", summary, len(got.GetOps()), !proto.Equal(req, orig))
	}
	op := got.GetOps()[0]
	if op.GetOp() != fusedQKNormRopeWorkerOp || op.GetUnpackOutputs() != 2 || op.GetArgs()[6].GetFloatVal() != 1e-6 {
		t.Fatalf("op = %v", op)
	}
	for i, ws := range []uint32{0, 1, 2, 3, 4, 5} {
		if op.GetArgs()[i].GetValueSlot() != ws {
			t.Fatalf("arg[%d] = %d, want %d", i, op.GetArgs()[i].GetValueSlot(), ws)
		}
	}
	if op.GetProvenanceId() != 2 || !proto.Equal(got.GetProvenance(), req.GetProvenance()) ||
		!got.GetCompile() || got.GetCompileMode() != "reduce-overhead" ||
		!slices.Equal(got.GetOutputSlots(), []uint32{6, 7}) ||
		!metaMatches(got.GetSlotMeta()[6], []int64{2, 4, 8, 64}, "bfloat16") ||
		!metaMatches(got.GetSlotMeta()[7], []int64{2, 4, 2, 64}, "bfloat16") {
		t.Fatalf("unexpected metadata/outputs: prov=%d compile=(%v,%q) outs=%v", op.GetProvenanceId(), got.GetCompile(), got.GetCompileMode(), got.GetOutputSlots())
	}

	fb := proto.CloneOf(req)
	fb.Ops[9].ProvenanceId, fb.Ops[17].ProvenanceId = 0, 0
	if gotFB, nFB := rewriteDefineFunction(fb, "cuda:0"); nFB != 1 || gotFB.GetOps()[0].GetProvenanceId() != 1 {
		t.Fatalf("fallback n=%d prov=%d, want 1 and 1", nFB, gotFB.GetOps()[0].GetProvenanceId())
	}
}

func TestRewriteDefineFunction_FusedQKNormRopeVariants(t *testing.T) {
	t.Run("2d_cos_sin_expand_commuted_and_intervening_consumer", func(t *testing.T) {
		const (
			bsz, seq, hq, hkv, d = 2, 4, 4, 2, 32
			dt                   = "float16"
		)
		b := newFnGraph("qk_2d_cos",
			testSlotMeta(dt, bsz, seq, hq, d), testSlotMeta(dt, bsz, seq, hkv, d),
			testSlotMeta(dt, d), testSlotMeta(dt, d), testSlotMeta(dt, seq, d), testSlotMeta(dt, seq, d))
		cosU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(4), intArg(-2)}}, testSlotMeta(dt, seq, 1, d))
		sinU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(5), intArg(1)}}, testSlotMeta(dt, seq, 1, d))
		cosExp := b.addOp(&pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(cosU), seqArg(intArg(bsz), intArg(seq), intArg(hq), intArg(d))}}, testSlotMeta(dt, bsz, seq, hq, d))
		sinExp := b.addOp(&pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(sinU), seqArg(intArg(bsz), intArg(seq), intArg(hq), intArg(d))}}, testSlotMeta(dt, bsz, seq, hq, d))
		qn := b.addOp(&pb.FunctionOp{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(0), seqArg(intArg(d)), slotArg(2), fltArg(1e-5)}}, testSlotMeta(dt, bsz, seq, hq, d))
		hi := b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(qn), intArg(-1), intArg(-d / 2), noneArg()}}, testSlotMeta(dt, bsz, seq, hq, d/2))
		neg := b.addOp(&pb.FunctionOp{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(hi)}}, testSlotMeta(dt, bsz, seq, hq, d/2))
		lo := b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(qn), intArg(-1), noneArg(), intArg(d / 2)}}, testSlotMeta(dt, bsz, seq, hq, d/2))
		rot := b.addOp(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(neg), slotArg(lo)), intArg(3)}}, testSlotMeta(dt, bsz, seq, hq, d))
		mSin := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(sinExp), slotArg(rot)}}, testSlotMeta(dt, bsz, seq, hq, d))
		mCos := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(cosExp), slotArg(qn)}}, testSlotMeta(dt, bsz, seq, hq, d))
		qOut := b.addOp(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(mSin), slotArg(mCos)}}, testSlotMeta(dt, bsz, seq, hq, d))
		qT := b.addOp(&pb.FunctionOp{Op: "aten.transpose.int", Args: []*pb.OpArg{slotArg(qOut), intArg(1), intArg(2)}}, testSlotMeta(dt, bsz, hq, seq, d))
		_, kOut := addQKRopeBranch(b, 1, 3, cosU, sinU, dt, bsz, seq, hkv, d, 1e-5, 0, 0)
		b.req.OutputSlots = []uint32{qT, kOut}

		got, fused := rewriteDefineFunction(b.req, "cuda:0")
		if fused != 1 || len(got.GetOps()) != 2 || got.GetOps()[0].GetOp() != fusedQKNormRopeWorkerOp ||
			got.GetOps()[1].GetOp() != "aten.transpose.int" || got.GetOps()[1].GetArgs()[0].GetValueSlot() != 6 ||
			!slices.Equal(got.GetOutputSlots(), []uint32{8, 7}) {
			t.Fatalf("fused=%d ops=%v outputs=%v", fused, got.GetOps(), got.GetOutputSlots())
		}
	})

	t.Run("stops_peeling_at_3d_cos_base_when_sin_is_native_3d", func(t *testing.T) {
		const (
			bsz, seq, hq, hkv, d = 1, 4, 4, 2, 16
			dt                   = "bfloat16"
		)
		b := newFnGraph("base_stop",
			testSlotMeta(dt, bsz, seq, hq, d), testSlotMeta(dt, bsz, seq, hkv, d),
			testSlotMeta(dt, d), testSlotMeta(dt, d), testSlotMeta(dt, seq, d), testSlotMeta(dt, 1, seq, d))
		cos3D := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(4), intArg(0)}}, testSlotMeta(dt, 1, seq, d))
		cosU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(cos3D), intArg(2)}}, testSlotMeta(dt, 1, seq, 1, d))
		sinU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(5), intArg(2)}}, testSlotMeta(dt, 1, seq, 1, d))
		_, qOut := addQKRopeBranch(b, 0, 2, cosU, sinU, dt, bsz, seq, hq, d, 1e-6, 0, 0)
		_, kOut := addQKRopeBranch(b, 1, 3, cosU, sinU, dt, bsz, seq, hkv, d, 1e-6, 0, 0)
		b.req.OutputSlots = []uint32{qOut, kOut}

		got, fused := rewriteDefineFunction(b.req, "cuda:0")
		if fused != 1 || len(got.GetOps()) != 2 || got.GetOps()[1].GetOp() != fusedQKNormRopeWorkerOp {
			t.Fatalf("fused=%d ops=%v, want unsqueeze(0) + fused_qk_norm_rope", fused, got.GetOps())
		}
	})

	t.Run("preserves_live_shared_intermediate_and_fuses_two_layers", func(t *testing.T) {
		const (
			bsz, seq, hq, hkv, d = 1, 4, 4, 2, 16
			dt                   = "float32"
		)
		b := newFnGraph("two_layers",
			testSlotMeta(dt, bsz, seq, hq, d), testSlotMeta(dt, bsz, seq, hkv, d),
			testSlotMeta(dt, bsz, seq, hq, d), testSlotMeta(dt, bsz, seq, hkv, d),
			testSlotMeta(dt, d), testSlotMeta(dt, bsz, seq, d), testSlotMeta(dt, bsz, seq, d))
		cosU := b.addOp(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(5), seqArg(intArg(bsz), intArg(seq), intArg(1), intArg(d))}}, testSlotMeta(dt, bsz, seq, 1, d))
		sinU := b.addOp(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(6), seqArg(intArg(bsz), intArg(seq), intArg(1), intArg(d))}}, testSlotMeta(dt, bsz, seq, 1, d))
		qn0, q0Out := addQKRopeBranch(b, 0, 4, cosU, sinU, dt, bsz, seq, hq, d, 1e-6, 0, 0)
		_, k0Out := addQKRopeBranch(b, 1, 4, cosU, sinU, dt, bsz, seq, hkv, d, 1e-6, 0, 0)
		_, q1Out := addQKRopeBranch(b, 2, 4, cosU, sinU, dt, bsz, seq, hq, d, 1e-6, 0, 0)
		_, k1Out := addQKRopeBranch(b, 3, 4, cosU, sinU, dt, bsz, seq, hkv, d, 1e-6, 0, 0)
		b.req.OutputSlots = []uint32{q0Out, k0Out, q1Out, k1Out, qn0}

		if got, fused := rewriteDefineFunction(b.req, "cuda:0"); fused != 2 || len(got.GetOps()) != 3 {
			t.Fatalf("fused=%d len(ops)=%d, want 2 and 3", fused, len(got.GetOps()))
		}
	})
}

func TestRewriteDefineFunction_FusedQKNormRopeRejections(t *testing.T) {
	for _, dev := range []string{"cpu", "tpu", "xla:0", ""} {
		req := baseQKNormRopeReq()
		if got, fused := rewriteDefineFunction(req, dev); fused != 0 || got != req {
			t.Fatalf("device %q fused=%d, want 0", dev, fused)
		}
	}
	cases := []struct {
		name             string
		wantFallbackRope bool
		build            func() *pb.DefineFunctionRequest
	}{
		{"mismatched_eps", true, func() *pb.DefineFunctionRequest {
			r := baseQKNormRopeReq()
			r.Ops[10].Args[3] = fltArg(1e-5)
			return r
		}},
		{"odd_head_dim", false, func() *pb.DefineFunctionRequest {
			r := baseQKNormRopeReq()
			for _, m := range r.SlotMeta {
				if m.Shape[len(m.Shape)-1] == 64 {
					m.Shape[len(m.Shape)-1] = 63
				}
			}
			r.Ops[2].Args[1], r.Ops[10].Args[1] = seqArg(intArg(63)), seqArg(intArg(63))
			return r
		}},
		{"wrong_unsqueeze_axis_bhsd", true, func() *pb.DefineFunctionRequest {
			b := newFnGraph("wrong_axis",
				testSlotMeta("bfloat16", 1, 4, 4, 16), testSlotMeta("bfloat16", 1, 4, 4, 16),
				testSlotMeta("bfloat16", 16), testSlotMeta("bfloat16", 16),
				testSlotMeta("bfloat16", 1, 4, 16), testSlotMeta("bfloat16", 1, 4, 16))
			cosU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(4), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			sinU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(5), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			_, qOut := addQKRopeBranch(b, 0, 2, cosU, sinU, "bfloat16", 1, 4, 4, 16, 1e-6, 0, 0)
			_, kOut := addQKRopeBranch(b, 1, 3, cosU, sinU, "bfloat16", 1, 4, 4, 16, 1e-6, 0, 0)
			b.req.OutputSlots = []uint32{qOut, kOut}
			return b.req
		}},
		{"wrong_cat_dim", false, func() *pb.DefineFunctionRequest { r := baseQKNormRopeReq(); r.Ops[6].Args[1] = intArg(2); return r }},
		{"wrong_slice_step", false, func() *pb.DefineFunctionRequest { r := baseQKNormRopeReq(); r.Ops[3].Args[4] = intArg(2); return r }},
		{"float64_dtype", false, func() *pb.DefineFunctionRequest {
			r := baseQKNormRopeReq()
			for _, m := range r.SlotMeta {
				m.Dtype = "float64"
			}
			return r
		}},
		{"mutation_barrier_between_q_and_k", false, func() *pb.DefineFunctionRequest {
			b := newFnGraph("qk_barrier",
				testSlotMeta("bfloat16", 1, 4, 4, 16), testSlotMeta("bfloat16", 1, 4, 2, 16),
				testSlotMeta("bfloat16", 16), testSlotMeta("bfloat16", 16),
				testSlotMeta("bfloat16", 1, 4, 16), testSlotMeta("bfloat16", 1, 4, 16))
			cosU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(4), intArg(-2)}}, testSlotMeta("bfloat16", 1, 4, 1, 16))
			sinU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(5), intArg(-2)}}, testSlotMeta("bfloat16", 1, 4, 1, 16))
			_, qOut := addQKRopeBranch(b, 0, 2, cosU, sinU, "bfloat16", 1, 4, 4, 16, 1e-6, 0, 0)
			b.addOp(&pb.FunctionOp{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(1), slotArg(1)}}, testSlotMeta("bfloat16", 1, 4, 2, 16))
			_, kOut := addQKRopeBranch(b, 1, 3, cosU, sinU, "bfloat16", 1, 4, 2, 16, 1e-6, 0, 0)
			b.req.OutputSlots = []uint32{qOut, kOut}
			return b.req
		}},
		{"k_defined_after_q_consumer", false, func() *pb.DefineFunctionRequest {
			b := newFnGraph("k_late",
				testSlotMeta("bfloat16", 1, 4, 4, 16), testSlotMeta("bfloat16", 1, 4, 2, 16),
				testSlotMeta("bfloat16", 16), testSlotMeta("bfloat16", 16),
				testSlotMeta("bfloat16", 1, 4, 16), testSlotMeta("bfloat16", 1, 4, 16))
			cosU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(4), intArg(-2)}}, testSlotMeta("bfloat16", 1, 4, 1, 16))
			sinU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(5), intArg(-2)}}, testSlotMeta("bfloat16", 1, 4, 1, 16))
			_, qOut := addQKRopeBranch(b, 0, 2, cosU, sinU, "bfloat16", 1, 4, 4, 16, 1e-6, 0, 0)
			qT := b.addOp(&pb.FunctionOp{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(qOut)}}, testSlotMeta("bfloat16", 1, 4, 4, 16))
			kLate := b.addOp(&pb.FunctionOp{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(1)}}, testSlotMeta("bfloat16", 1, 4, 2, 16))
			_, kOut := addQKRopeBranch(b, kLate, 3, cosU, sinU, "bfloat16", 1, 4, 2, 16, 1e-6, 0, 0)
			b.req.OutputSlots = []uint32{qT, kOut}
			return b.req
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := tc.build()
			orig := proto.CloneOf(req)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if tc.wantFallbackRope {
				if len(summary) != 1 || summary[0].GetRule() != fusedQKRopeRuleName ||
					hasOp(got, fusedQKNormRopeWorkerOp) || !hasOp(got, fusedQKRopeWorkerOp) || !proto.Equal(req, orig) {
					t.Fatalf("summary=%v hasNormRope=%v hasRope=%v, want fused_qk_rope fallback only",
						summary, hasOp(got, fusedQKNormRopeWorkerOp), hasOp(got, fusedQKRopeWorkerOp))
				}
				return
			}
			if len(summary) != 0 || got != req || !proto.Equal(req, orig) {
				t.Fatalf("summary=%v samePtr=%v, want 0 and untouched", summary, got == req)
			}
		})
	}
}

func baseMoETopKSoftmaxReq(rows, experts, topK int64, renorm, upcast bool) *pb.DefineFunctionRequest {
	b := newFnGraph("moe_router", testSlotMeta("bfloat16", rows, experts))
	softIn, probDtype := uint32(0), "bfloat16"
	if upcast {
		softIn = b.addOp(&pb.FunctionOp{
			Op:     "aten._to_copy.default",
			Args:   []*pb.OpArg{slotArg(0)},
			Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: dtypeArg("float32")}},
		}, testSlotMeta("float32", rows, experts))
		probDtype = "float32"
	}
	probs := b.addOp(&pb.FunctionOp{
		Op: "aten._softmax.default", Args: []*pb.OpArg{slotArg(softIn), intArg(-1), boolArg(false)},
	}, testSlotMeta(probDtype, rows, experts))
	topkOut := b.addOp(&pb.FunctionOp{
		Op: "aten.topk.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(probs), intArg(topK), intArg(-1)},
	}, testSlotMeta(probDtype, rows, topK), testSlotMeta("int64", rows, topK))
	weights, ids := topkOut, topkOut+1
	if renorm {
		denom := b.addOp(&pb.FunctionOp{
			Op: "aten.sum.dim_IntList", Args: []*pb.OpArg{slotArg(weights), seqArg(intArg(-1)), boolArg(true)},
		}, testSlotMeta(probDtype, rows, 1))
		weights = b.addOp(&pb.FunctionOp{
			Op: "aten.div.Tensor", Args: []*pb.OpArg{slotArg(weights), slotArg(denom)},
		}, testSlotMeta(probDtype, rows, topK))
	}
	if upcast {
		weights = b.addOp(&pb.FunctionOp{
			Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(weights), dtypeArg("bfloat16")},
		}, testSlotMeta("bfloat16", rows, topK))
	}
	b.req.OutputSlots = []uint32{weights, ids}
	return b.req
}

func TestRewriteDefineFunction_MoETopKSoftmax(t *testing.T) {
	t.Run("fp32_upcast_renorm_downcast_prunes_all_and_preserves_provenance", func(t *testing.T) {
		req := baseMoETopKSoftmaxReq(4, 128, 8, true, true)
		req.Compile, req.CompileMode, req.Provenance = true, "reduce-overhead", testProvenance()
		req.Ops[1].ProvenanceId, req.Ops[2].ProvenanceId, req.Ops[4].ProvenanceId = 1, 2, 3
		orig := proto.CloneOf(req)

		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != moeTopKSoftmaxRuleName || summary[0].GetAppliedCount() != 1 ||
			!proto.Equal(req, orig) || len(got.GetOps()) != 1 {
			t.Fatalf("summary=%v len(ops)=%d", summary, len(got.GetOps()))
		}
		op := got.GetOps()[0]
		if op.GetOp() != moeTopKSoftmaxWorkerOp || op.GetUnpackOutputs() != 2 ||
			op.GetArgs()[0].GetValueSlot() != 0 || op.GetArgs()[1].GetIntVal() != 8 || !op.GetArgs()[2].GetBoolVal() ||
			op.GetProvenanceId() != 2 || !slices.Equal(got.GetOutputSlots(), []uint32{1, 2}) ||
			!metaMatches(got.GetSlotMeta()[1], []int64{4, 8}, "bfloat16") ||
			!metaMatches(got.GetSlotMeta()[2], []int64{4, 8}, "int64") ||
			!got.GetCompile() || got.GetCompileMode() != "reduce-overhead" {
			t.Fatalf("unexpected rewrite result: op=%v outputs=%v", op, got.GetOutputSlots())
		}
		fb := proto.CloneOf(req)
		fb.Ops[2].ProvenanceId = 0
		if gotFB, nFB := rewriteDefineFunction(fb, "cuda:0"); nFB != 1 || gotFB.GetOps()[0].GetProvenanceId() != 3 {
			t.Fatalf("fallback n=%d prov=%d, want 1 and 3", nFB, gotFB.GetOps()[0].GetProvenanceId())
		}
	})

	t.Run("softmax_int_dtype_fp32_max_rows_8_and_3d_logits", func(t *testing.T) {
		b := newFnGraph("moe_3d", testSlotMeta("bfloat16", 2, 4, 64))
		probs := b.addOp(&pb.FunctionOp{Op: "aten.softmax.int", Args: []*pb.OpArg{slotArg(0), intArg(-1), dtypeArg("float32")}}, testSlotMeta("float32", 2, 4, 64))
		topkOut := b.addOp(&pb.FunctionOp{Op: "aten.topk.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(probs), intArg(4), intArg(2)}}, testSlotMeta("float32", 2, 4, 4), testSlotMeta("int64", 2, 4, 4))
		wOut := b.addOp(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(topkOut)}, Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: dtypeArg("bfloat16")}}}, testSlotMeta("bfloat16", 2, 4, 4))
		b.req.OutputSlots = []uint32{wOut, topkOut + 1}

		got, fused := rewriteDefineFunction(b.req, "cuda:0")
		if fused != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetArgs()[0].GetValueSlot() != 0 ||
			got.GetOps()[0].GetArgs()[1].GetIntVal() != 4 || got.GetOps()[0].GetArgs()[2].GetBoolVal() ||
			!metaMatches(got.GetSlotMeta()[1], []int64{2, 4, 4}, "bfloat16") ||
			!metaMatches(got.GetSlotMeta()[2], []int64{2, 4, 4}, "int64") {
			t.Fatalf("fused=%d ops=%v", fused, got.GetOps())
		}
	})

	t.Run("half_to_float_with_single_downcast", func(t *testing.T) {
		b := newFnGraph("moe_h2f", testSlotMeta("float16", 1, 32))
		probs := b.addOp(&pb.FunctionOp{Op: "aten._softmax.default", Args: []*pb.OpArg{slotArg(0), intArg(-1), boolArg(true)}}, testSlotMeta("float32", 1, 32))
		topkOut := b.addOp(&pb.FunctionOp{Op: "aten.topk.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(probs), intArg(2)}}, testSlotMeta("float32", 1, 2), testSlotMeta("int64", 1, 2))
		wOut := b.addOp(&pb.FunctionOp{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(topkOut), dtypeArg("float16")}}, testSlotMeta("float16", 1, 2))
		b.req.OutputSlots = []uint32{wOut, topkOut + 1}

		if got, fused := rewriteDefineFunction(b.req, "cuda:0"); fused != 1 || len(got.GetOps()) != 1 || got.GetOps()[0].GetArgs()[0].GetValueSlot() != 0 {
			t.Fatalf("fused=%d ops=%v", fused, got.GetOps())
		}
	})

	t.Run("fp32_upcast_with_two_downcasts_keeps_distinct_buffers", func(t *testing.T) {
		b := newFnGraph("moe_two_downcasts", testSlotMeta("bfloat16", 2, 16))
		up := b.addOp(&pb.FunctionOp{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(0), dtypeArg("float32")}}, testSlotMeta("float32", 2, 16))
		probs := b.addOp(&pb.FunctionOp{Op: "aten._softmax.default", Args: []*pb.OpArg{slotArg(up), intArg(-1), boolArg(false)}}, testSlotMeta("float32", 2, 16))
		topkOut := b.addOp(&pb.FunctionOp{Op: "aten.topk.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(probs), intArg(4)}}, testSlotMeta("float32", 2, 4), testSlotMeta("int64", 2, 4))
		w1 := b.addOp(&pb.FunctionOp{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(topkOut), dtypeArg("bfloat16")}}, testSlotMeta("bfloat16", 2, 4))
		w2 := b.addOp(&pb.FunctionOp{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(topkOut), dtypeArg("bfloat16")}}, testSlotMeta("bfloat16", 2, 4))
		b.req.OutputSlots = []uint32{w1, w2, topkOut + 1}

		got, fused := rewriteDefineFunction(b.req, "cuda:0")
		if fused != 1 || len(got.GetOps()) != 4 || got.GetOutputSlots()[0] == got.GetOutputSlots()[1] {
			t.Fatalf("fused=%d len(ops)=%d outputs=%v, want distinct downcast outputs", fused, len(got.GetOps()), got.GetOutputSlots())
		}
	})

	t.Run("live_sum_output_falls_back_to_renormalize_false", func(t *testing.T) {
		b := newFnGraph("moe_live_sum", testSlotMeta("bfloat16", 4, 32))
		probs := b.addOp(&pb.FunctionOp{Op: "aten._softmax.default", Args: []*pb.OpArg{slotArg(0), intArg(-1), boolArg(false)}}, testSlotMeta("bfloat16", 4, 32))
		topkOut := b.addOp(&pb.FunctionOp{Op: "aten.topk.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(probs), intArg(4)}}, testSlotMeta("bfloat16", 4, 4), testSlotMeta("int64", 4, 4))
		denom := b.addOp(&pb.FunctionOp{Op: "aten.sum.dim_IntList", Args: []*pb.OpArg{slotArg(topkOut), seqArg(intArg(-1)), boolArg(true)}}, testSlotMeta("bfloat16", 4, 1))
		renorm := b.addOp(&pb.FunctionOp{Op: "aten.div.Tensor", Args: []*pb.OpArg{slotArg(topkOut), slotArg(denom)}}, testSlotMeta("bfloat16", 4, 4))
		b.req.OutputSlots = []uint32{renorm, topkOut + 1, denom}

		got, fused := rewriteDefineFunction(b.req, "cuda:0")
		if fused != 1 || len(got.GetOps()) != 3 || got.GetOps()[0].GetOp() != moeTopKSoftmaxWorkerOp || got.GetOps()[0].GetArgs()[2].GetBoolVal() {
			t.Fatalf("fused=%d ops=%v, want moe_topk_softmax(renorm=false) + sum + div", fused, got.GetOps())
		}
	})
}

func TestRewriteDefineFunction_MoETopKSoftmaxRejections(t *testing.T) {
	for _, dev := range []string{"cpu", "tpu", "xla:0", ""} {
		req := baseMoETopKSoftmaxReq(4, 128, 8, true, true)
		if got, fused := rewriteDefineFunction(req, dev); fused != 0 || got != req {
			t.Fatalf("device %q fused=%d, want 0", dev, fused)
		}
	}
	cases := []struct {
		name  string
		build func() *pb.DefineFunctionRequest
	}{
		{"rows_gt_8_2d", func() *pb.DefineFunctionRequest { return baseMoETopKSoftmaxReq(9, 128, 8, true, true) }},
		{"rows_gt_8_3d", func() *pb.DefineFunctionRequest {
			b := newFnGraph("moe_9_3d", testSlotMeta("bfloat16", 3, 3, 64))
			probs := b.addOp(&pb.FunctionOp{Op: "aten._softmax.default", Args: []*pb.OpArg{slotArg(0), intArg(-1), boolArg(false)}}, testSlotMeta("bfloat16", 3, 3, 64))
			topkOut := b.addOp(&pb.FunctionOp{Op: "aten.topk.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(probs), intArg(4)}}, testSlotMeta("bfloat16", 3, 3, 4), testSlotMeta("int64", 3, 3, 4))
			b.req.OutputSlots = []uint32{topkOut, topkOut + 1}
			return b.req
		}},
		{"wrong_softmax_dim", func() *pb.DefineFunctionRequest {
			r := baseMoETopKSoftmaxReq(4, 128, 8, false, false)
			r.Ops[0].Args[1] = intArg(0)
			return r
		}},
		{"wrong_topk_dim", func() *pb.DefineFunctionRequest {
			r := baseMoETopKSoftmaxReq(4, 128, 8, false, false)
			r.Ops[1].Args[2] = intArg(0)
			return r
		}},
		{"topk_largest_false", func() *pb.DefineFunctionRequest {
			r := baseMoETopKSoftmaxReq(4, 128, 8, false, false)
			r.Ops[1].Args = append(r.Ops[1].Args, boolArg(false))
			return r
		}},
		{"topk_sorted_false", func() *pb.DefineFunctionRequest {
			r := baseMoETopKSoftmaxReq(4, 128, 8, false, false)
			r.Ops[1].Args = append(r.Ops[1].Args, boolArg(true), boolArg(false))
			return r
		}},
		{"topk_exceeds_experts", func() *pb.DefineFunctionRequest { return baseMoETopKSoftmaxReq(4, 8, 9, false, false) }},
		{"half_to_float_without_downcast", func() *pb.DefineFunctionRequest {
			b := newFnGraph("h2f_no_downcast", testSlotMeta("bfloat16", 4, 32))
			probs := b.addOp(&pb.FunctionOp{Op: "aten._softmax.default", Args: []*pb.OpArg{slotArg(0), intArg(-1), boolArg(true)}}, testSlotMeta("float32", 4, 32))
			topkOut := b.addOp(&pb.FunctionOp{Op: "aten.topk.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(probs), intArg(4)}}, testSlotMeta("float32", 4, 4), testSlotMeta("int64", 4, 4))
			b.req.OutputSlots = []uint32{topkOut, topkOut + 1}
			return b.req
		}},
		{"half_to_float_two_downcasts", func() *pb.DefineFunctionRequest {
			b := newFnGraph("h2f_two_downcasts", testSlotMeta("bfloat16", 4, 32))
			probs := b.addOp(&pb.FunctionOp{Op: "aten._softmax.default", Args: []*pb.OpArg{slotArg(0), intArg(-1), boolArg(true)}}, testSlotMeta("float32", 4, 32))
			topkOut := b.addOp(&pb.FunctionOp{Op: "aten.topk.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(probs), intArg(4)}}, testSlotMeta("float32", 4, 4), testSlotMeta("int64", 4, 4))
			w1 := b.addOp(&pb.FunctionOp{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(topkOut), dtypeArg("bfloat16")}}, testSlotMeta("bfloat16", 4, 4))
			w2 := b.addOp(&pb.FunctionOp{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(topkOut), dtypeArg("bfloat16")}}, testSlotMeta("bfloat16", 4, 4))
			b.req.OutputSlots = []uint32{w1, w2, topkOut + 1}
			return b.req
		}},
		{"wrong_indices_dtype", func() *pb.DefineFunctionRequest {
			r := baseMoETopKSoftmaxReq(4, 32, 4, false, false)
			r.SlotMeta[3].Dtype = "int32"
			return r
		}},
		{"float64_logits", func() *pb.DefineFunctionRequest {
			r := baseMoETopKSoftmaxReq(4, 32, 4, false, false)
			for _, i := range []int{0, 1, 2} {
				r.SlotMeta[i].Dtype = "float64"
			}
			return r
		}},
		{"mutation_barrier_between_softmax_and_topk", func() *pb.DefineFunctionRequest {
			b := newFnGraph("moe_barrier", testSlotMeta("bfloat16", 4, 32))
			probs := b.addOp(&pb.FunctionOp{Op: "aten._softmax.default", Args: []*pb.OpArg{slotArg(0), intArg(-1), boolArg(false)}}, testSlotMeta("bfloat16", 4, 32))
			b.addOp(&pb.FunctionOp{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(0), slotArg(0)}}, testSlotMeta("bfloat16", 4, 32))
			topkOut := b.addOp(&pb.FunctionOp{Op: "aten.topk.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(probs), intArg(4)}}, testSlotMeta("bfloat16", 4, 4), testSlotMeta("int64", 4, 4))
			b.req.OutputSlots = []uint32{topkOut, topkOut + 1}
			return b.req
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := tc.build()
			orig := proto.CloneOf(req)
			if got, fused := rewriteDefineFunction(req, "cuda:0"); fused != 0 || got != req || !proto.Equal(req, orig) {
				t.Fatalf("fused=%d samePtr=%v, want 0 and untouched", fused, got == req)
			}
		})
	}
}

func TestRewriteDefineFunction_PreservesWhileLoop(t *testing.T) {
	loopOp := &pb.FunctionOp{
		WhileLoop: &pb.WhileLoopOp{
			Cond: &pb.FunctionSubgraph{
				NumInputs: 2,
				Ops: []*pb.FunctionOp{
					{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(4)}},
				},
				OutputSlots: []uint32{2},
			},
			Body: &pb.FunctionSubgraph{
				NumInputs: 2,
				Ops: []*pb.FunctionOp{
					{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
				},
				OutputSlots: []uint32{2},
			},
			CarriedSlots:   []uint32{4},
			InvariantSlots: []uint32{3},
			MaxIterations:  8,
		},
	}

	req := baseAddRMSNormReq()
	req.CompileMode = "reduce-overhead"
	req.Ops = append(req.Ops, loopOp)
	req.SlotMeta = append(req.SlotMeta, &pb.SlotMeta{Shape: []int64{2, 4}, Dtype: "bfloat16"})
	req.OutputSlots = []uint32{6, 3}
	orig := proto.CloneOf(req)

	g, ok := newSSAGraph(req)
	if !ok || g == nil || g.nodes[3].pure || !slices.Equal(g.nodes[3].outputs, []uint32{6}) || !slices.Equal(g.nodes[3].inputs, []uint32{4, 3}) {
		t.Fatalf("newSSAGraph(while_loop) = (%v, %v), want valid graph with impure while_loop barrier", g, ok)
	}
	wantLoopOp := proto.CloneOf(loopOp)
	wantLoopOp.WhileLoop.CarriedSlots = []uint32{3}
	wantLoopOp.WhileLoop.InvariantSlots = []uint32{4}

	got, fused := rewriteDefineFunction(req, "cuda:0")
	if fused != 1 || len(got.GetOps()) != 3 || got.GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp ||
		!proto.Equal(got.GetOps()[2], wantLoopOp) || !slices.Equal(got.GetOutputSlots(), []uint32{6, 4}) {
		t.Fatalf("rewriteDefineFunction(while_loop) = (fused=%d, ops=%v, outputs=%v), unexpected result",
			fused, got.GetOps(), got.GetOutputSlots())
	}
	gotRules, fusedRules := rewriteDefineFunctionWithRules(req, defaultRewriteRules)
	if fusedRules != 1 || !proto.Equal(gotRules, got) {
		t.Fatalf("rewriteDefineFunctionWithRules(while_loop) = (fused=%d), want 1 matching rewriteDefineFunction", fusedRules)
	}
	if !proto.Equal(req, orig) {
		t.Fatalf("rewriteDefineFunction mutated while_loop request")
	}

	// Verify router.Server.DefineFunction forwards the while_loop op intact on a CUDA session.
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})
	routerSrv := NewServer(nil, "", "", "")
	routerSrv.UseLocalAgent(agentAddr)
	client := startRouterGRPC(t, routerSrv)

	cudaSess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession(cuda): %v", err)
	}
	fwdReq := proto.CloneOf(req)
	fwdReq.SessionId = cudaSess.GetSessionId()
	if _, err := client.DefineFunction(ctx, fwdReq); err != nil {
		t.Fatalf("DefineFunction(while_loop): %v", err)
	}
	worker.mu.Lock()
	reqs := append([]*pb.DefineFunctionRequest(nil), worker.definedReqs...)
	worker.mu.Unlock()
	if len(reqs) != 1 {
		t.Fatalf("forwarded %d DefineFunction calls, want 1", len(reqs))
	}
	if len(reqs[0].GetOps()) != 3 || reqs[0].GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp ||
		!proto.Equal(reqs[0].GetOps()[2], wantLoopOp) {
		t.Fatalf("forwarded while_loop op = %v, want fused_add_rmsnorm + %v", reqs[0].GetOps(), wantLoopOp)
	}
}

func TestRegisterRewriteRule(t *testing.T) {
	noopMatch := func(*ssaGraph, *ssaNode) *ssaRewrite { return nil }
	noopBounded := func(*ssaGraph, *ssaNode, int64, bool) *ssaRewrite { return nil }

	t.Run("built-in rules self-register in deterministic order with pure ops", func(t *testing.T) {
		wantNames := []string{
			hcMixesRuleName,
			bf16IndexedMatvecRuleName,
			csa2AttentionRuleName,
			fp4GroupedMMRuleName,
			fp4IndexedMatvecRuleName,
			fp8BlockGroupedMMRuleName,
			fp8BlockIndexedMatvecRuleName,
			fp8BlockLinearRuleName,
			fusedAddRMSNormRuleName,
			fusedQKNormRopeRuleName,
			fusedQKRopeRuleName,
			gqaAttentionRuleName,
			hcPostResidualRuleName,
			hcPreRMSNormRuleName,
			hcSinkhornRuleName,
			moeRouterTopKRuleName,
			moeTopKSoftmaxRuleName,
			tpAllGatherArgmaxRuleName,
			fp4IndexedMatvecSwiGLURuleName,
			fp4IndexedMatvecWeightedSumRuleName,
			hcPostPreRMSNormRuleName,
			tpAllReduceHCPostPreRMSNormRuleName,
			csa2DecodeAttentionRuleName,
			horizontalFP8RuleName,
			horizontalMMRuleName,
			fp8BlockLinearSwiGLURuleName,
			bf16MatvecRuleName,
		}
		gotNames := make([]string, len(defaultRewriteRules))
		for i, r := range defaultRewriteRules {
			gotNames[i] = r.name
		}
		if !slices.Equal(gotNames, wantNames) {
			t.Fatalf("defaultRewriteRules = %v, want %v", gotNames, wantNames)
		}
		for _, op := range []string{csa2DecodeAttentionWorkerOp, tpAllReduceHCPostPreRMSNormWorkerOp} {
			if isPureOp(&pb.FunctionOp{Op: op}) {
				t.Fatalf("expected impure op %q not to be marked pure", op)
			}
		}
		for _, op := range []string{
			bf16IndexedMatvecWorkerOp,
			bf16MatvecWorkerOp,
			csa2AttentionWorkerOp,
			fp4GroupedMMWorkerOp,
			fp4IndexedMatvecWorkerOp,
			fp4IndexedMatvecSwiGLUWorkerOp,
			fp4IndexedMatvecWeightedSumWorkerOp,
			fp8BlockGroupedMMWorkerOp,
			fp8BlockIndexedMatvecWorkerOp,
			fp8BlockLinearSwiGLUWorkerOp,
			fp8BlockLinearWorkerOp,
			fusedAddRMSNormWorkerOp,
			fusedQKNormRopeWorkerOp,
			fusedQKRopeWorkerOp,
			gqaAttentionWorkerOp,
			hcMixesWorkerOp,
			hcPostPreRMSNormWorkerOp,
			hcPostResidualWorkerOp,
			hcPreRMSNormWorkerOp,
			hcSinkhornWorkerOp,
			moeRouterTopKWorkerOp,
			moeTopKSoftmaxWorkerOp,
			TPAllGatherOp,
		} {
			if !isPureOp(&pb.FunctionOp{Op: op}) {
				t.Fatalf("expected self-registered op %q to be pure", op)
			}
		}
	})

	t.Run("ordering is independent of registration order and allowlists pure ops", func(t *testing.T) {
		input := []ssaRewriteRule{
			{name: "zeta", priority: 0, pureOps: []string{"vxpu.zeta.default"}, match: noopMatch},
			{name: "alpha", priority: 10, catalogOp: "vxpu::alpha", pureOps: []string{"vxpu.shared.default"}, matchBounded: noopBounded},
			{name: "beta", priority: 0, pureOps: []string{"vxpu.beta.default", "vxpu.shared.default"}, match: noopMatch},
			{name: "early", priority: -5, match: noopMatch},
		}
		wantOrder := []string{"early", "beta", "zeta", "alpha"}

		var forward, reverse []ssaRewriteRule
		pureFwd, pureRev := make(map[string]bool), make(map[string]bool)
		for _, r := range input {
			forward = registerRewriteRuleInto(forward, pureFwd, r)
		}
		for i := len(input) - 1; i >= 0; i-- {
			reverse = registerRewriteRuleInto(reverse, pureRev, input[i])
		}

		for label, got := range map[string][]ssaRewriteRule{"forward": forward, "reverse": reverse} {
			names := make([]string, len(got))
			for i, r := range got {
				names[i] = r.name
			}
			if !slices.Equal(names, wantOrder) {
				t.Fatalf("%s order = %v, want %v", label, names, wantOrder)
			}
		}
		for _, op := range []string{"vxpu.zeta.default", "vxpu.beta.default", "vxpu.shared.default"} {
			if !pureFwd[op] || !pureRev[op] {
				t.Fatalf("pure op %q missing after registration (fwd=%v rev=%v)", op, pureFwd[op], pureRev[op])
			}
		}
	})

	t.Run("invalid registrations panic without mutating pure ops", func(t *testing.T) {
		cases := []struct {
			name  string
			setup []ssaRewriteRule
			rule  ssaRewriteRule
		}{
			{"empty name", nil, ssaRewriteRule{name: "  ", match: noopMatch}},
			{"both match and matchBounded nil", nil, ssaRewriteRule{name: "bad"}},
			{"both match and matchBounded set", nil, ssaRewriteRule{name: "both", catalogOp: "vxpu::both", match: noopMatch, matchBounded: noopBounded}},
			{"matchBounded with empty catalogOp", nil, ssaRewriteRule{name: "bounded_no_catalog", catalogOp: " ", matchBounded: noopBounded}},
			{"duplicate name", []ssaRewriteRule{{name: "dup", match: noopMatch}}, ssaRewriteRule{name: "dup", match: noopMatch}},
			{"empty device", nil, ssaRewriteRule{name: "bad_device", devices: []string{"cuda", " "}, match: noopMatch}},
			{"empty pure op after valid pure op", nil, ssaRewriteRule{name: "bad_pure", pureOps: []string{"vxpu.partial.default", " "}, match: noopMatch}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				pure := make(map[string]bool)
				defer func() {
					if recover() == nil {
						t.Fatalf("expected panic for %s", tc.name)
					}
					if len(pure) != 0 {
						t.Fatalf("panicking registration mutated pure map: %v", pure)
					}
				}()
				registerRewriteRuleInto(tc.setup, pure, tc.rule)
			})
		}
	})
}

func TestActiveRewriteRulesForMPS(t *testing.T) {
	for _, dev := range []string{"mps", "mps:0"} {
		if active := activeRewriteRulesForDevice(dev, defaultRewriteRules); len(active) != 0 {
			var names []string
			for _, r := range active {
				names = append(names, r.name)
			}
			t.Errorf("activeRewriteRulesForDevice(%q) = %v, want none (CUDA/TPU rules must not fire on MPS)", dev, names)
		}
	}
}
