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
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protojson"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type pagedKVTestWorker struct {
	pb.UnimplementedTensorWorkerServer

	mu         sync.Mutex
	nextHandle uint64
	cancel     context.CancelFunc
	events     []string
	freed      []uint64
	freeCtxErr error
	callReqs   []*pb.CallFunctionRequest
}

func (w *pagedKVTestWorker) PutTensor(_ context.Context, req *pb.PutTensorRequest) (*pb.PutTensorResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.events = append(w.events, "PutTensor")
	w.nextHandle++
	return &pb.PutTensorResponse{Tensor: &pb.TensorMeta{Handle: 77 + w.nextHandle - 1, Shape: req.GetShape(), Dtype: req.GetDtype()}}, nil
}

func (w *pagedKVTestWorker) RunOps(_ context.Context, req *pb.RunOpsRequest) (*pb.RunOpsResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.cancel != nil {
		w.cancel()
		return nil, context.Canceled
	}
	opName := ""
	if len(req.GetOps()) > 0 {
		opName = req.GetOps()[0].GetOp()
	}
	w.events = append(w.events, "RunOps:"+opName)
	results := make([]*pb.OpResult, len(req.GetOps()))
	for i := range req.GetOps() {
		w.nextHandle++
		results[i] = &pb.OpResult{Kind: &pb.OpResult_Tensor{Tensor: &pb.TensorMeta{Handle: 100 + w.nextHandle}}}
	}
	return &pb.RunOpsResponse{Results: results}, nil
}

func (w *pagedKVTestWorker) CallFunction(_ context.Context, req *pb.CallFunctionRequest) (*pb.CallFunctionResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.events = append(w.events, "CallFunction")
	w.callReqs = append(w.callReqs, req)
	return &pb.CallFunctionResponse{Outputs: []*pb.TensorMeta{{Handle: 999}}}, nil
}

func (w *pagedKVTestWorker) FreeTensors(ctx context.Context, req *pb.FreeTensorsRequest) (*pb.FreeTensorsResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.freeCtxErr = ctx.Err()
	w.freed = append(w.freed, req.GetHandles()...)
	return &pb.FreeTensorsResponse{FreedCount: uint64(len(req.GetHandles()))}, nil
}

func (w *pagedKVTestWorker) TensorStream(stream grpc.BidiStreamingServer[pb.StreamRequest, pb.StreamResponse]) error {
	openReq, err := stream.Recv()
	if err != nil {
		return err
	}
	if err := stream.Send(&pb.StreamResponse{Frame: &pb.StreamResponse_StreamOpened{StreamOpened: &pb.StreamOpened{SessionId: openReq.GetOpenStream().GetSessionId()}}}); err != nil {
		return err
	}
	for {
		req, err := stream.Recv()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if sr := req.GetSync(); sr != nil {
			if err := stream.Send(&pb.StreamResponse{Frame: &pb.StreamResponse_SyncReply{SyncReply: &pb.StreamSyncReply{RequestId: sr.GetRequestId()}}}); err != nil {
				return err
			}
		}
	}
}

func TestRouterPagedKV_EdgeCases(t *testing.T) {
	plan := &pagedKVFunctionPlan{
		origNumInputs: 4, batchSize: 1, sMax: 8, pageSize: 4, maxBlocks: 2,
		slots: []pagedKVSlot{
			{slot: 2, shape: []int64{2, 2, 4, 8}, dtype: "float32"},
			{slot: 3, shape: []int64{2, 2, 4, 8}, dtype: "float32"},
		},
	}

	t.Run("rollback_detaches_canceled_context", func(t *testing.T) {
		reqCtx, cancel := context.WithCancel(t.Context())
		defer cancel()
		fake := &pagedKVTestWorker{cancel: cancel}
		addr := startTestGRPC(t, func(s *grpc.Server) { pb.RegisterTensorWorkerServer(s, fake) })
		srv := NewServer(nil, "", "", "")
		srv.workerSessions.Put("s1", &workerSession{endpoint: addr, device: "cpu"})
		t.Cleanup(func() { _ = srv.Close() })
		rs, err := srv.resolveWorkerSession(t.Context(), "s1")
		if err != nil {
			t.Fatalf("resolveWorkerSession: %v", err)
		}
		srv.pagedKV.registerFunction("s1", 1, plan)
		if _, _, err := srv.pagedKV.translateCall(reqCtx, "s1", rs, 1, []uint64{10, 11, 12, 13}, nil); err == nil {
			t.Fatalf("expected error on canceled RunOps")
		}
		fake.mu.Lock()
		defer fake.mu.Unlock()
		if fake.freeCtxErr != nil || !slices.Equal(fake.freed, []uint64{77}) {
			t.Fatalf("rollback FreeTensors = (ctxErr=%v, handles=%v), want (nil, [77])", fake.freeCtxErr, fake.freed)
		}
	})

	t.Run("call_function_runs_prefix_ops_before_pool_bind", func(t *testing.T) {
		fake := &pagedKVTestWorker{}
		addr := startTestGRPC(t, func(s *grpc.Server) { pb.RegisterTensorWorkerServer(s, fake) })
		srv := NewServer(nil, "", "", "")
		srv.workerSessions.Put("s1", &workerSession{endpoint: addr, device: "cpu"})
		t.Cleanup(func() { _ = srv.Close() })
		srv.pagedKV.registerFunction("s1", 1, plan)

		_, err := srv.CallFunction(t.Context(), &pb.CallFunctionRequest{
			SessionId:    "s1",
			Handle:       1,
			InputHandles: []uint64{10, 11, 12, 13},
			PrefixOps:    []*pb.BatchOp{{Op: "aten.zeros.default", OutputHandles: []uint64{12}}},
		})
		if err != nil {
			t.Fatalf("CallFunction: %v", err)
		}
		fake.mu.Lock()
		defer fake.mu.Unlock()
		wantEvents := []string{"RunOps:aten.zeros.default", "PutTensor", "RunOps:aten.arange.default", "RunOps:vxpu.paged_kv_write.default", "CallFunction"}
		if !slices.Equal(fake.events, wantEvents) {
			t.Fatalf("events = %v, want %v", fake.events, wantEvents)
		}
		if len(fake.callReqs) != 1 || len(fake.callReqs[0].GetPrefixOps()) != 0 {
			t.Fatalf("forwarded CallFunction still carried PrefixOps: %v", fake.callReqs)
		}
	})

	t.Run("concurrent_unary_frees_release_block_table", func(t *testing.T) {
		fake := &pagedKVTestWorker{}
		addr := startTestGRPC(t, func(s *grpc.Server) { pb.RegisterTensorWorkerServer(s, fake) })
		srv := NewServer(nil, "", "", "")
		srv.workerSessions.Put("s1", &workerSession{endpoint: addr, device: "cpu"})
		t.Cleanup(func() { _ = srv.Close() })
		srv.pagedKV.registerFunction("s1", 1, plan)
		sess := srv.pagedKV.getSession("s1")
		grp := &pagedKVGroup{batchSize: 1, sMax: 8, pageSize: 4, maxBlocks: 2, blockTableHandle: 77, livePools: 2}
		sess.pools[12] = pagedKVPoolEntry{poolHandle: 201, group: grp}
		sess.pools[13] = pagedKVPoolEntry{poolHandle: 202, group: grp}

		var extraA, extraB []uint64
		commitA, err := srv.preparePagedKVUnary(t.Context(), "s1", nil, []uint64{12}, func(e []uint64) { extraA = e })
		if err != nil {
			t.Fatalf("prepareA: %v", err)
		}
		commitB, err := srv.preparePagedKVUnary(t.Context(), "s1", nil, []uint64{13}, func(e []uint64) { extraB = e })
		if err != nil {
			t.Fatalf("prepareB: %v", err)
		}
		if !slices.Equal(extraA, []uint64{201}) || !slices.Equal(extraB, []uint64{202}) {
			t.Fatalf("peeked extras = (%v, %v), want ([201], [202])", extraA, extraB)
		}
		commitA()
		commitB()
		fake.mu.Lock()
		defer fake.mu.Unlock()
		if !slices.Equal(fake.freed, []uint64{77}) {
			t.Fatalf("remaining block_table cleanup freed = %v, want [77]", fake.freed)
		}
	})

	t.Run("stream_rejects_reserved_sync_id", func(t *testing.T) {
		fake := &pagedKVTestWorker{}
		workerAddr := startTestGRPC(t, func(s *grpc.Server) { pb.RegisterTensorWorkerServer(s, fake) })
		srv := NewServer(nil, "", "", "")
		srv.workerSessions.Put("s1", &workerSession{endpoint: workerAddr, device: "cpu"})
		t.Cleanup(func() { _ = srv.Close() })
		routerAddr := startTestGRPC(t, func(s *grpc.Server) { pb.RegisterTensorWorkerServer(s, srv) })

		conn, err := grpc.NewClient(routerAddr, grpc.WithTransportCredentials(insecure.NewCredentials()))
		if err != nil {
			t.Fatalf("grpc.NewClient: %v", err)
		}
		defer func() { _ = conn.Close() }()
		st, err := pb.NewTensorWorkerClient(conn).TensorStream(t.Context())
		if err != nil {
			t.Fatalf("TensorStream: %v", err)
		}
		if err := st.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_OpenStream{OpenStream: &pb.StreamOpen{SessionId: "s1"}}}); err != nil {
			t.Fatalf("Send open: %v", err)
		}
		if _, err := st.Recv(); err != nil {
			t.Fatalf("Recv opened: %v", err)
		}
		if err := st.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_Sync{Sync: &pb.StreamSync{RequestId: routerInternalStreamSyncID}}}); err != nil {
			t.Fatalf("Send reserved sync: %v", err)
		}
		if _, err := st.Recv(); status.Code(err) != codes.InvalidArgument {
			t.Fatalf("reserved sync reply err = %v, want InvalidArgument", err)
		}
	})
}

func TestRouterPagedKV_Qwen25Parity(t *testing.T) {
	const checkImport = "import torch_vxpu, vxpu.remote_compile, vxpu.models.qwen2_5"
	traceDir := t.TempDir()
	pyBin, pyPath, contigAddr := startRouterWithRealWorker(t, checkImport)
	_, _, pagedAddr := startRouterWithRealWorkerOptions(t, checkImport, "", traceDir, func(s *Server) {
		s.UsePagedKVPageSize(4)
	})

	const script = `
import gc, os, sys, torch, torch_vxpu
from vxpu import remote_compile, worker_pb2
from vxpu.models.qwen2_5 import Qwen2_5Config, Qwen2_5ForCausalLM

contig_addr, paged_addr = sys.argv[1], sys.argv[2]
req_device = os.environ.get("VXPU_TEST_DEVICE", "cpu") or "cpu"
torch.manual_seed(7)

cfg = Qwen2_5Config(
    vocab_size=128, hidden_size=64, intermediate_size=128,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    head_dim=16, tie_word_embeddings=True, dtype=torch.float32,
)
state = {k: v.detach().clone() for k, v in Qwen2_5ForCausalLM(cfg).eval().state_dict().items()}
batch_size, prompt_len, decode_steps, max_cache_len = 2, 10, 5, 24
prompt = torch.randint(0, cfg.vocab_size, (batch_size, prompt_len), dtype=torch.long)

def run_on_router(addr):
    torch._dynamo.reset()
    with torch_vxpu.connect(addr, device=req_device) as sess:
        model = Qwen2_5ForCausalLM(cfg).eval()
        model.load_state_dict(state)
        model = model.to("vxpu")
        compiled = torch.compile(model, backend=remote_compile.make_backend(compile=False), fullgraph=True, dynamic=False)
        with torch.no_grad():
            # 1. Compiled prefill + multi-step decode + direct KV cache readback.
            cache = model.allocate_cache(batch_size=batch_size, max_cache_len=max_cache_len)
            pos = torch.arange(prompt_len, dtype=torch.long, device="vxpu")
            logits = compiled(prompt.to("vxpu"), cache=cache, cache_position=pos).cpu()
            outputs = [logits]
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            for step in range(decode_steps):
                dpos = torch.tensor([prompt_len + step], dtype=torch.long, device="vxpu")
                logits = compiled(next_tok.to("vxpu"), cache=cache, cache_position=dpos).cpu()
                outputs.append(logits)
                next_tok = logits[:, -1:, :].argmax(dim=-1)
            k0_snapshot = cache.k_cache[0].cpu()
            del cache

            # 2. Eager prefill -> compiled paged decode sync-in, then piggybacked free cleanup.
            cache2 = model.allocate_cache(batch_size=batch_size, max_cache_len=max_cache_len)
            eager_logits = model(prompt.to("vxpu"), cache=cache2, cache_position=pos).cpu()
            tok2 = eager_logits[:, -1:, :].argmax(dim=-1)
            for step in range(2):
                dpos = torch.tensor([prompt_len + step], dtype=torch.long, device="vxpu")
                step_logits = compiled(tok2.to("vxpu"), cache=cache2, cache_position=dpos).cpu()
                outputs.append(step_logits)
                tok2 = step_logits[:, -1:, :].argmax(dim=-1)
            del cache2
            gc.collect()
            _ = (torch.ones(1, device="vxpu") + 1).cpu()
            live = sess._stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sess.session_id)).live_tensors
        del model, compiled
        return outputs, k0_snapshot, live

contig_out, contig_k0, contig_live = run_on_router(contig_addr)
paged_out, paged_k0, paged_live = run_on_router(paged_addr)
assert len(contig_out) == len(paged_out) == 1 + decode_steps + 2
for i, (want, got) in enumerate(zip(contig_out, paged_out)):
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), f"step {i} max_diff={(want - got).abs().max().item()}"
    assert torch.equal(got.argmax(dim=-1), want.argmax(dim=-1)), f"step {i} argmax mismatch"
assert torch.allclose(paged_k0, contig_k0, atol=1e-4, rtol=1e-4), f"k0 readback max_diff={(paged_k0 - contig_k0).abs().max().item()}"
assert paged_live == contig_live, f"leaked worker tensors after piggybacked frees: paged={paged_live} contig={contig_live}"
print(f"OK steps={len(paged_out)} live={paged_live} max_diff={max((w - g).abs().max().item() for w, g in zip(contig_out, paged_out)):.2e}")
`

	cmd := exec.CommandContext(t.Context(), pyBin, "-c", script, contigAddr, pagedAddr)
	cmd.Env = append(os.Environ(), "PYTHONPATH="+pyPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("Qwen2.5 paged KV parity script failed: %v\nOutput:\n%s", err, string(out))
	}
	t.Logf("parity output: %s", strings.TrimSpace(string(out)))

	// Verify FunctionTraceArtifacts confirm paged_kv rewrote both prefill and decode graphs.
	matches, err := filepath.Glob(filepath.Join(traceDir, "*.json"))
	if err != nil || len(matches) < 2 {
		t.Fatalf("expected at least 2 trace artifacts (prefill + decode), got %v (err=%v)", matches, err)
	}
	pagedArtifacts := 0
	for _, path := range matches {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read trace %s: %v", path, err)
		}
		var art pb.FunctionTraceArtifact
		if err := protojson.Unmarshal(raw, &art); err != nil {
			t.Fatalf("unmarshal trace %s: %v", path, err)
		}
		hasPaged := false
		for _, rw := range art.GetRewrites() {
			if rw.GetRule() == pagedKVRuleName && rw.GetAppliedCount() == 2 {
				hasPaged = true
			}
		}
		if !hasPaged {
			continue
		}
		pagedArtifacts++
		var writes, attns int
		for _, op := range art.GetPostRewrite().GetOps() {
			switch op.GetOp() {
			case pagedKVWriteWorkerOp:
				writes++
			case pagedGQAAttentionWorkerOp:
				attns++
			case "aten.scaled_dot_product_attention.default", gqaAttentionWorkerOp:
				t.Fatalf("trace %s still contains non-paged attention op %q", path, op.GetOp())
			}
		}
		if writes != 2 || attns != 2 {
			t.Fatalf("trace %s paged ops = (writes=%d, attns=%d), want (2, 2)", path, writes, attns)
		}
	}
	if pagedArtifacts < 2 {
		t.Fatalf("expected paged_kv trace artifacts for both prefill and decode, got %d of %d", pagedArtifacts, len(matches))
	}
}
