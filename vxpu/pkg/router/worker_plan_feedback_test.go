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
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func testRewritableDecodeReq(sessionID string, boundWeight uint64) *pb.DefineFunctionRequest {
	return &pb.DefineFunctionRequest{
		SessionId: sessionID, Name: "decode_block", NumInputs: 3,
		BoundInputHandles: []uint64{boundWeight}, OutputSlots: []uint32{6}, Compile: true,
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 1, 16384), testSlotMeta("bfloat16", 1, 16384),
			testSlotMeta("bfloat16", 16384), testSlotMeta("bfloat16", 16384, 16384),
			testSlotMeta("bfloat16", 1, 16384), testSlotMeta("bfloat16", 1, 16384), testSlotMeta("bfloat16", 1, 16384),
		},
		Ops: []*pb.FunctionOp{
			{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
			{Op: "aten.rms_norm.default", Args: []*pb.OpArg{
				slotArg(4),
				{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: []*pb.OpArg{{Kind: &pb.OpArg_IntVal{IntVal: 16384}}}}}},
				slotArg(2), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}},
			}},
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(5), slotArg(3)}},
		},
	}
}

func newTestPlanFeedbackRouter(t *testing.T) (*Server, *fakeTensorWorker, pb.TensorWorkerClient, string) {
	t.Helper()
	worker := newFakeTensorWorker()
	worker.deviceProps = &pb.DeviceProperties{Name: "NVIDIA L4", TotalMemoryBytes: 24 << 30}
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})
	srv := NewServer(nil, "", "", "nvidia-l4")
	srv.UseLocalAgent(agentAddr)
	client := startRouterGRPC(t, srv)
	sess, err := client.CreateSession(t.Context(), &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	return srv, worker, client, sess.GetSessionId()
}

func hasOp(req *pb.DefineFunctionRequest, opName string) bool {
	return slices.ContainsFunc(req.GetOps(), func(op *pb.FunctionOp) bool { return op.GetOp() == opName })
}

func setFnStats(worker *fakeTensorWorker, sid string, fn *pb.FunctionStatsInfo) {
	worker.statsResp[sid] = &pb.GetSessionStatsResponse{
		SessionId: sid, Device: "cuda:0", LiveFunctions: 1, Functions: []*pb.FunctionStatsInfo{fn},
	}
}

func TestRouterPlanFeedback_EagerFallbackBackoffAndSurfacing(t *testing.T) {
	ctx := t.Context()
	srv, worker, client, sid := newTestPlanFeedbackRouter(t)

	def1, err := client.DefineFunction(ctx, testRewritableDecodeReq(sid, 101))
	if err != nil || !hasOp(worker.definedReqs[0], fusedAddRMSNormWorkerOp) {
		t.Fatalf("DefineFunction(1) err=%v fused=%v, want fused", err, len(worker.definedReqs) > 0 && hasOp(worker.definedReqs[0], fusedAddRMSNormWorkerOp))
	}

	// One eager fallback observation (polled twice unchanged) does not trigger backoff yet.
	setFnStats(worker, sid, &pb.FunctionStatsInfo{
		Handle: def1.GetHandle(), Name: "decode_block", CallCount: 1, WarmCallCount: 1, WarmMeanMs: 18.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK, CompileBackend: "inductor",
	})
	for i := range 2 {
		stats, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid})
		if err != nil {
			t.Fatalf("GetSessionStats(%d): %v", i, err)
		}
		if fn := stats.GetFunctions()[0]; fn.GetPlanVariant() != planVariantRewritten || fn.GetPlanBackoffReason() != "" {
			t.Fatalf("poll %d plan stats = (%q, %q), want (rewritten, empty)", i, fn.GetPlanVariant(), fn.GetPlanBackoffReason())
		}
	}

	// Second distinct eager fallback observation activates backoff.
	worker.statsResp[sid].Functions[0].CallCount = 2
	worker.statsResp[sid].Functions[0].WarmCallCount = 2
	stats, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid})
	if err != nil || stats.GetFunctions()[0].GetPlanBackoffReason() != "eager_fallback" {
		t.Fatalf("GetSessionStats(2nd obs) err=%v reason=%q, want eager_fallback", err, stats.GetFunctions()[0].GetPlanBackoffReason())
	}

	// Subsequent DefineFunction (with a different bound weight handle) backs off to baseline.
	def2, err := client.DefineFunction(ctx, testRewritableDecodeReq(sid, 202))
	if err != nil || hasOp(worker.definedReqs[1], fusedAddRMSNormWorkerOp) {
		t.Fatalf("DefineFunction(2) err=%v, expected baseline without %s", err, fusedAddRMSNormWorkerOp)
	}
	setFnStats(worker, sid, &pb.FunctionStatsInfo{
		Handle: def2.GetHandle(), Name: "decode_block", CallCount: 10, WarmCallCount: 8, WarmMeanMs: 6.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED, CompileBackend: "inductor",
	})
	stats, err = client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid})
	if err != nil {
		t.Fatalf("GetSessionStats(baseline): %v", err)
	}
	if fn := stats.GetFunctions()[0]; fn.GetPlanVariant() != planVariantBaseline || fn.GetPlanBackoffReason() != "eager_fallback" {
		t.Fatalf("baseline stats = (%q, %q), want (baseline, eager_fallback)", fn.GetPlanVariant(), fn.GetPlanBackoffReason())
	}

	rec := httptest.NewRecorder()
	srv.ManagementHandler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "baseline · backoff: eager_fallback") {
		t.Fatalf("management UI missing active backoff badge (status=%d)", rec.Code)
	}

	// FreeFunctions and CloseSession clear per-handle state while retaining learned backoff across sessions.
	if _, err := client.FreeFunctions(ctx, &pb.FreeFunctionsRequest{SessionId: sid, Handles: []uint64{def1.GetHandle(), def2.GetHandle()}}); err != nil {
		t.Fatalf("FreeFunctions: %v", err)
	}
	srv.planFeedback.mu.Lock()
	handleCount := len(srv.planFeedback.handles)
	srv.planFeedback.mu.Unlock()
	if handleCount != 0 {
		t.Fatalf("expected 0 handle observations after FreeFunctions, got %d", handleCount)
	}
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}
	sess2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession(2): %v", err)
	}
	if _, err := client.DefineFunction(ctx, testRewritableDecodeReq(sess2.GetSessionId(), 303)); err != nil || hasOp(worker.definedReqs[2], fusedAddRMSNormWorkerOp) {
		t.Fatalf("DefineFunction(sess2) err=%v, expected faster baseline backoff to persist", err)
	}
}

func TestRouterPlanFeedback_RooflineBackoffAndRecoveryWhenBaselineSlower(t *testing.T) {
	ctx := t.Context()
	_, worker, client, sid := newTestPlanFeedbackRouter(t)

	def1, err := client.DefineFunction(ctx, testRewritableDecodeReq(sid, 101))
	if err != nil {
		t.Fatalf("DefineFunction(1): %v", err)
	}
	for _, warm := range []uint64{5, 10} {
		setFnStats(worker, sid, &pb.FunctionStatsInfo{
			Handle: def1.GetHandle(), Name: "decode_block", CallCount: warm + 1, WarmCallCount: warm, WarmMeanMs: 20.0,
			CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED, CompileBackend: "inductor",
		})
		if _, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid}); err != nil {
			t.Fatalf("GetSessionStats(warm=%d): %v", warm, err)
		}
	}

	def2, err := client.DefineFunction(ctx, testRewritableDecodeReq(sid, 101))
	if err != nil || hasOp(worker.definedReqs[1], fusedAddRMSNormWorkerOp) {
		t.Fatalf("DefineFunction(2) err=%v, expected roofline regression backoff to baseline", err)
	}

	// Baseline is measurably slower (30 ms > 20 ms), so the planner recovers to rewritten without flapping.
	setFnStats(worker, sid, &pb.FunctionStatsInfo{
		Handle: def2.GetHandle(), Name: "decode_block", CallCount: 7, WarmCallCount: 6, WarmMeanMs: 30.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED, CompileBackend: "inductor",
	})
	if _, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid}); err != nil {
		t.Fatalf("GetSessionStats(baseline): %v", err)
	}

	def3, err := client.DefineFunction(ctx, testRewritableDecodeReq(sid, 101))
	if err != nil || !hasOp(worker.definedReqs[2], fusedAddRMSNormWorkerOp) {
		t.Fatalf("DefineFunction(3) err=%v, expected recovery to rewritten plan", err)
	}
	for _, warm := range []uint64{5, 10} {
		setFnStats(worker, sid, &pb.FunctionStatsInfo{
			Handle: def3.GetHandle(), Name: "decode_block", CallCount: warm + 1, WarmCallCount: warm, WarmMeanMs: 20.0,
			CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED, CompileBackend: "inductor",
		})
		if _, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid}); err != nil {
			t.Fatalf("GetSessionStats(recovered warm=%d): %v", warm, err)
		}
	}
	if _, err := client.DefineFunction(ctx, testRewritableDecodeReq(sid, 101)); err != nil || !hasOp(worker.definedReqs[3], fusedAddRMSNormWorkerOp) {
		t.Fatalf("DefineFunction(4) err=%v, expected planner to stay on faster rewritten plan", err)
	}
}

func TestPlanFeedbackController_BoundsAndSessionCleanup(t *testing.T) {
	c := &planFeedbackController{maxEntries: 2}
	for i, sig := range []string{"sig-a", "sig-b", "sig-c"} {
		plan := DefinedFunctionPlan{
			Name: "fn_" + sig, FeedbackKey: planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: sig},
			RewriteSignature: "fused_add_rmsnorm=1", PlanVariant: planVariantRewritten,
		}
		for call := uint64(1); call <= 2; call++ {
			c.observe(fmt.Sprintf("sess-%d", i), plan, &pb.FunctionStatsInfo{
				Handle: 1, CallCount: call, WarmCallCount: call, WarmMeanMs: 15.0,
				CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK,
			})
		}
	}
	if len(c.entries) != 2 {
		t.Fatalf("entries len = %d, want bounded cap 2", len(c.entries))
	}
	if backedOff, _ := c.shouldBackoff(planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "sig-a"}); backedOff {
		t.Fatalf("expected oldest entry sig-a to be evicted")
	}
	if backedOff, reason := c.shouldBackoff(planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "sig-c"}); !backedOff || reason != "eager_fallback" {
		t.Fatalf("expected newest entry sig-c to remain backed off, got (%v, %q)", backedOff, reason)
	}
	c.forgetSessionPrefix("sess-")
	if len(c.handles) != 0 {
		t.Fatalf("handles len = %d after forgetSessionPrefix, want 0", len(c.handles))
	}
}

func TestRouterPlanFeedback_CloseSessionTracePreservesAnnotationsAndFeedsBackoff(t *testing.T) {
	ctx := t.Context()
	traceDir := filepath.Join(t.TempDir(), "traces")
	srv, worker, client, sid := newTestPlanFeedbackRouter(t)
	srv.UseFunctionTraceDir(traceDir)

	def1, err := client.DefineFunction(ctx, testRewritableDecodeReq(sid, 101))
	if err != nil || !hasOp(worker.definedReqs[0], fusedAddRMSNormWorkerOp) {
		t.Fatalf("DefineFunction(1) err=%v, want fused", err)
	}

	// First eager fallback observed via GetSessionStats (not backed off yet).
	setFnStats(worker, sid, &pb.FunctionStatsInfo{
		Handle: def1.GetHandle(), Name: "decode_block", CallCount: 1, WarmCallCount: 1, WarmMeanMs: 18.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK, CompileBackend: "inductor",
	})
	if _, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid}); err != nil {
		t.Fatalf("GetSessionStats: %v", err)
	}

	// Second eager fallback is only fetched by captureSessionStatsBeforeClose during CloseSession.
	worker.statsResp[sid].Functions[0].CallCount = 2
	worker.statsResp[sid].Functions[0].WarmCallCount = 2
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}

	files := listTraceJSONFiles(t, traceDir)
	if len(files) != 1 {
		t.Fatalf("got %d trace files (%v), want 1", len(files), files)
	}
	stats := readTraceArtifact(t, files[0]).GetStats()
	if stats.GetPlanVariant() != planVariantRewritten || stats.GetPlanBackoffReason() != "eager_fallback" {
		t.Fatalf("trace stats after CloseSession = (%q, %q), want (rewritten, eager_fallback)", stats.GetPlanVariant(), stats.GetPlanBackoffReason())
	}

	// Final stats observed during CloseSession activate backoff for the next session.
	sess2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession(2): %v", err)
	}
	if _, err := client.DefineFunction(ctx, testRewritableDecodeReq(sess2.GetSessionId(), 202)); err != nil || hasOp(worker.definedReqs[1], fusedAddRMSNormWorkerOp) {
		t.Fatalf("DefineFunction(sess2) err=%v, expected CloseSession feedback to trigger baseline backoff", err)
	}
}
