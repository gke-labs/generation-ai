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

	// Mutating the returned BoundInputHandles slice must not mutate the caller's request.
	got.BoundInputHandles[0] = 99
	if req.GetBoundInputHandles()[0] != 42 {
		t.Fatalf("BoundInputHandles aliased caller slice")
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
