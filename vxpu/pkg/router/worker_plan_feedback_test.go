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
	"math"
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

func TestRouterPlanFeedback_CostModelCalibration(t *testing.T) {
	ctx := t.Context()
	srv, worker, client, sid := newTestPlanFeedbackRouter(t)

	def1, err := client.DefineFunction(ctx, testRewritableDecodeReq(sid, 101))
	if err != nil {
		t.Fatalf("DefineFunction(1): %v", err)
	}
	plan1, ok := srv.functionPlans.Get(functionPlanKey{sessionID: sid, handle: def1.GetHandle()})
	if !ok {
		t.Fatalf("expected DefinedFunctionPlan for handle %d", def1.GetHandle())
	}
	wantFeatures := ExtractCostFeatures(worker.definedReqs[0], plan1.Hardware)
	if plan1.HardwareKey != "cuda:NVIDIA L4" || plan1.Hardware.HBMGBps <= 0 || plan1.CostFeatures != wantFeatures {
		t.Fatalf("recorded plan = (key=%q, hw=%+v, features=%+v), want (cuda:NVIDIA L4, HBMGBps>0, %+v)",
			plan1.HardwareKey, plan1.Hardware, plan1.CostFeatures, wantFeatures)
	}
	if _, ok := srv.CostModelCalibrator().Stats(plan1.HardwareKey); ok {
		t.Fatalf("expected no calibration stats before warm observations")
	}

	poll := func(sessionID string, fn *pb.FunctionStatsInfo) {
		t.Helper()
		setFnStats(worker, sessionID, fn)
		if _, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sessionID}); err != nil {
			t.Fatalf("GetSessionStats: %v", err)
		}
	}

	// Below badPlanMinWarmCalls and eager-fallback stats must not calibrate.
	poll(sid, &pb.FunctionStatsInfo{
		Handle: def1.GetHandle(), Name: "decode_block", CallCount: 4, WarmCallCount: 4, WarmMeanMs: 4.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	})
	poll(sid, &pb.FunctionStatsInfo{
		Handle: def1.GetHandle(), Name: "decode_block", CallCount: 6, WarmCallCount: 5, WarmMeanMs: 25.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK,
	})
	if _, ok := srv.CostModelCalibrator().Stats(plan1.HardwareKey); ok {
		t.Fatalf("expected sub-threshold and eager-fallback polls to be ignored")
	}

	// Valid warm observation calibrates the hardware model in microseconds.
	ref := NewLatencyCostModel(plan1.Hardware)
	ref.Observe(plan1.CostFeatures, 4.0*1000.0)
	poll(sid, &pb.FunctionStatsInfo{
		Handle: def1.GetHandle(), Name: "decode_block", CallCount: 7, WarmCallCount: 6, WarmMeanMs: 4.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	})
	got, ok := srv.CostModelCalibrator().Stats(plan1.HardwareKey)
	if !ok || got != ref.Stats() {
		t.Fatalf("Stats after 1st valid obs = (%+v, %v), want (%+v, true)", got, ok, ref.Stats())
	}

	// Identical poll, CallCount-only bump with unchanged WarmCallCount, and invalid latencies do not double-count or poison.
	poll(sid, &pb.FunctionStatsInfo{
		Handle: def1.GetHandle(), Name: "decode_block", CallCount: 7, WarmCallCount: 6, WarmMeanMs: 4.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	})
	poll(sid, &pb.FunctionStatsInfo{
		Handle: def1.GetHandle(), Name: "decode_block", CallCount: 8, WarmCallCount: 6, WarmMeanMs: 4.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	})
	for i, badMs := range []float64{0, -1.5, math.NaN(), math.Inf(1)} {
		warm := uint64(7 + i)
		poll(sid, &pb.FunctionStatsInfo{
			Handle: def1.GetHandle(), Name: "decode_block", CallCount: warm + 2, WarmCallCount: warm, WarmMeanMs: badMs,
			CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
		})
	}
	if after, ok := srv.CostModelCalibrator().Stats(plan1.HardwareKey); !ok || after != got {
		t.Fatalf("Stats mutated by duplicate/invalid polls = (%+v, %v), want unchanged (%+v)", after, ok, got)
	}

	// Increased WarmCallCount on the same handle records a new calibration observation.
	ref.Observe(plan1.CostFeatures, 4.2*1000.0)
	poll(sid, &pb.FunctionStatsInfo{
		Handle: def1.GetHandle(), Name: "decode_block", CallCount: 13, WarmCallCount: 11, WarmMeanMs: 4.2,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	})
	if after, ok := srv.CostModelCalibrator().Stats(plan1.HardwareKey); !ok || after != ref.Stats() {
		t.Fatalf("Stats after increased WarmCallCount = (%+v, %v), want (%+v, true)", after, ok, ref.Stats())
	}

	// Out-of-order stale poll must not regress handle state or cause a duplicate calibration on re-poll.
	poll(sid, &pb.FunctionStatsInfo{
		Handle: def1.GetHandle(), Name: "decode_block", CallCount: 12, WarmCallCount: 10, WarmMeanMs: 4.1,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	})
	poll(sid, &pb.FunctionStatsInfo{
		Handle: def1.GetHandle(), Name: "decode_block", CallCount: 13, WarmCallCount: 11, WarmMeanMs: 4.2,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	})
	if after, ok := srv.CostModelCalibrator().Stats(plan1.HardwareKey); !ok || after != ref.Stats() {
		t.Fatalf("Stats mutated by out-of-order poll = (%+v, %v), want unchanged (%+v)", after, ok, ref.Stats())
	}

	// Dynamic WhileLoopOp (FixedIterations == 0) functions must not calibrate because WarmMeanMs spans N steps.
	dynLoopReq := &pb.DefineFunctionRequest{
		SessionId: sid, Name: "dynamic_decode_loop", NumInputs: 1, BoundInputHandles: []uint64{102},
		Ops: []*pb.FunctionOp{{WhileLoop: &pb.WhileLoopOp{
			Cond: &pb.FunctionSubgraph{
				NumInputs:   2,
				Ops:         []*pb.FunctionOp{{Op: "aten.full.default", Args: []*pb.OpArg{seqArg(), {Kind: &pb.OpArg_BoolVal{BoolVal: true}}}}},
				OutputSlots: []uint32{2},
				SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 4096), testSlotMeta("bfloat16", 4096, 4096), testSlotMeta("bool")},
			},
			Body: &pb.FunctionSubgraph{
				NumInputs:   2,
				Ops:         []*pb.FunctionOp{{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}},
				OutputSlots: []uint32{2},
				SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 4096), testSlotMeta("bfloat16", 4096, 4096), testSlotMeta("bfloat16", 1, 4096)},
			},
			CarriedSlots: []uint32{0}, InvariantSlots: []uint32{1}, FixedIterations: 0,
		}}},
		OutputSlots: []uint32{2},
		SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 4096), testSlotMeta("bfloat16", 4096, 4096), testSlotMeta("bfloat16", 1, 4096)},
	}
	dynDef, err := client.DefineFunction(ctx, dynLoopReq)
	if err != nil {
		t.Fatalf("DefineFunction(dynamic loop): %v", err)
	}
	dynPlan, ok := srv.functionPlans.Get(functionPlanKey{sessionID: sid, handle: dynDef.GetHandle()})
	if !ok || !dynPlan.Roofline.HasDynamicLoop {
		t.Fatalf("expected HasDynamicLoop DefinedFunctionPlan, got (%+v, %v)", dynPlan, ok)
	}
	poll(sid, &pb.FunctionStatsInfo{
		Handle: dynDef.GetHandle(), Name: dynLoopReq.GetName(), CallCount: 12, WarmCallCount: 10, WarmMeanMs: 500.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	})
	if after, ok := srv.CostModelCalibrator().Stats(plan1.HardwareKey); !ok || after != ref.Stats() {
		t.Fatalf("Stats mutated by dynamic WhileLoopOp = (%+v, %v), want unchanged (%+v)", after, ok, ref.Stats())
	}

	// A second session's baseline (unrewritten) function shares the calibrator and updates it even without rewrite feedback state.
	sess2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession(2): %v", err)
	}
	baseReq := &pb.DefineFunctionRequest{
		SessionId: sess2.GetSessionId(), Name: "baseline_mm", NumInputs: 1, BoundInputHandles: []uint64{202},
		Ops:         []*pb.FunctionOp{{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}},
		OutputSlots: []uint32{2},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 2, 4096),
			testSlotMeta("bfloat16", 4096, 4096),
			testSlotMeta("bfloat16", 2, 4096),
		},
	}
	def2, err := client.DefineFunction(ctx, baseReq)
	if err != nil {
		t.Fatalf("DefineFunction(2): %v", err)
	}
	plan2, ok := srv.functionPlans.Get(functionPlanKey{sessionID: sess2.GetSessionId(), handle: def2.GetHandle()})
	if !ok || plan2.PlanVariant != planVariantBaseline {
		t.Fatalf("expected baseline DefinedFunctionPlan, got (%+v, %v)", plan2, ok)
	}
	ref.Observe(plan2.CostFeatures, 1.2*1000.0)
	poll(sess2.GetSessionId(), &pb.FunctionStatsInfo{
		Handle: def2.GetHandle(), Name: baseReq.GetName(), CallCount: 6, WarmCallCount: 5, WarmMeanMs: 1.2,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	})
	if after, ok := srv.CostModelCalibrator().Stats(plan2.HardwareKey); !ok || after != ref.Stats() || after.ObservationCount != 3 {
		t.Fatalf("Stats after cross-session baseline obs = (%+v, %v), want (%+v, true)", after, ok, ref.Stats())
	}
}
