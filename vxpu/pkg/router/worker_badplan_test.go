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
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func TestEvaluateFunctionPlanHealth(t *testing.T) {
	basePlan := DefinedFunctionPlan{
		Name:        "decode_step",
		Accelerator: "NVIDIA RTX PRO 6000",
		Hardware:    mustRooflineHardware(t, "g4-standard-48"),
		Roofline: FunctionRoofline{
			WeightBytes: 8_000_000_000, HBMBytes: 8_000_000_000, FLOPs: 1.6e10,
			MemoryTimeMs: 5.0, PredictedMinMs: 5.0, Bottleneck: RooflineBottleneckMemory,
		},
		Rewrites:     []*pb.FunctionRewriteRuleInfo{{Rule: "fused_add_rmsnorm", AppliedCount: 32}},
		ShapeSummary: "inputs=[bfloat16[1,4096]]; bound_weights=64; ops=96 (aten.mm.default x64)",
	}

	// Healthy plan (>= 70% roofline) and clamped >100% plan are not flagged.
	if got := EvaluateFunctionPlanHealth(basePlan, &pb.FunctionStatsInfo{
		Handle: 1, WarmCallCount: 10, WarmMeanMs: 6.5, CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	}); got.BadPlan || got.IssueURL != "" {
		t.Fatalf("healthy plan flagged: %+v", got)
	}
	if got := EvaluateFunctionPlanHealth(basePlan, &pb.FunctionStatsInfo{
		Handle: 1, WarmCallCount: 8, WarmMeanMs: 4.0, CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
	}); got.BadPlan || got.Utilization != 1.0 {
		t.Fatalf("expected healthy clamped utilization=1.0, got %+v", got)
	}

	// EAGER_FALLBACK is flagged with compile error and redacts private tokens even across the truncation boundary.
	longErr := strings.Repeat("x", maxCompileErrorRunes-15) + " secret-pod.default.svc.cluster.local 10.128.0.4:50052 projects/private-proj"
	fb := EvaluateFunctionPlanHealth(basePlan, &pb.FunctionStatsInfo{
		Handle: 2, WarmCallCount: 1, WarmMeanMs: 8.0,
		CompileStatus:  pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK,
		CompileBackend: "tpu", CompileError: longErr,
	})
	if !fb.BadPlan || fb.Reason != "eager_fallback" || !strings.Contains(fb.IssueBody, "EAGER_FALLBACK") || !strings.Contains(fb.IssueBody, "<redacted>") {
		t.Fatalf("unexpected fallback health: %+v", fb)
	}
	for _, secret := range []string{"secret-pod", "cluster.local", "10.128.0.4", "private-proj"} {
		if strings.Contains(fb.IssueBody, secret) || strings.Contains(fb.IssueURL, secret) {
			t.Errorf("fallback report leaked %q", secret)
		}
	}

	// Compiled but severely underperforming plan (20% roofline on 5 ms predicted) produces a valid GitHub issue URL.
	slow := EvaluateFunctionPlanHealth(basePlan, &pb.FunctionStatsInfo{
		Handle: 3, WarmCallCount: 12, WarmMeanMs: 25.0,
		CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED, CompileBackend: "inductor",
	})
	if !slow.BadPlan || slow.Reason != "low_roofline_utilization" {
		t.Fatalf("expected low_roofline_utilization BADPLAN, got %+v", slow)
	}
	assertNear(t, "utilization", slow.Utilization, 0.20, 1e-6)
	u, err := url.Parse(slow.IssueURL)
	if err != nil || u.Host != "github.com" || u.Path != "/gke-labs/generation-ai/issues/new" || u.Query().Get("labels") != "BADPLAN" || u.Query().Get("body") != slow.IssueBody {
		t.Fatalf("unexpected issue URL %q (err=%v)", slow.IssueURL, err)
	}
	for _, want := range []string{"predicted_min_ms", "actual_warm_ms", "roofline_utilization_pct", "20.0%", "fused_add_rmsnorm", "bfloat16[1,4096]"} {
		if !strings.Contains(slow.IssueBody, want) {
			t.Errorf("IssueBody missing %q", want)
		}
	}

	// Tiny sub-ms op, too few warm calls, and dynamic loops are not falsely flagged.
	tiny := basePlan
	tiny.Roofline.PredictedMinMs = 0.2
	dyn := basePlan
	dyn.Roofline.HasDynamicLoop = true
	for _, tc := range []struct {
		plan  DefinedFunctionPlan
		calls uint64
	}{{tiny, 50}, {basePlan, 4}, {dyn, 20}} {
		if got := EvaluateFunctionPlanHealth(tc.plan, &pb.FunctionStatsInfo{
			Handle: 4, WarmCallCount: tc.calls, WarmMeanMs: 200.0, CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
		}); got.BadPlan {
			t.Fatalf("unexpected BADPLAN for %+v", tc)
		}
	}
}

func TestRouterDefineFunctionRooflineCacheAndBadPlanReport(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	worker.deviceProps = &pb.DeviceProperties{Name: "NVIDIA L4", TotalMemoryBytes: 24 << 30}
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})
	srv := NewServer(nil, "", "", "nvidia-l4")
	srv.UseLocalAgent(agentAddr)
	client := startRouterGRPC(t, srv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()

	defResp, err := client.DefineFunction(ctx, &pb.DefineFunctionRequest{
		SessionId: sid, Name: "decode_proj", NumInputs: 1, BoundInputHandles: []uint64{101}, OutputSlots: []uint32{2},
		SlotMeta: []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 16384), testSlotMeta("bfloat16", 16384, 16384), testSlotMeta("bfloat16", 1, 16384)},
		Ops:      []*pb.FunctionOp{{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}},
	})
	if err != nil {
		t.Fatalf("DefineFunction: %v", err)
	}
	fnHandle := defResp.GetHandle()
	if plan, ok := srv.functionPlans.Get(functionPlanKey{sessionID: sid, handle: fnHandle}); !ok || plan.Accelerator != "NVIDIA L4" || plan.Roofline.PredictedMinMs < 1.5 {
		t.Fatalf("unexpected cached plan: ok=%v plan=%+v", ok, plan)
	}

	worker.statsResp[sid] = &pb.GetSessionStatsResponse{
		SessionId: sid, Device: "cuda:0", LiveFunctions: 1,
		Functions: []*pb.FunctionStatsInfo{{
			Handle: fnHandle, Name: "decode_proj", CallCount: 10, WarmCallCount: 10, WarmMeanMs: 15.0,
			CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED, CompileBackend: "inductor",
		}},
	}
	bad := srv.EvaluateSessionPlanHealth(sid, worker.statsResp[sid].GetFunctions())
	if len(bad) != 1 || bad[0].Reason != "low_roofline_utilization" {
		t.Fatalf("EvaluateSessionPlanHealth = %+v, want 1 low_roofline_utilization", bad)
	}
	for _, secret := range []string{sid, workerAddr, agentAddr, "127.0.0.1"} {
		if strings.Contains(bad[0].IssueURL, secret) || strings.Contains(bad[0].IssueBody, secret) {
			t.Errorf("report leaked %q", secret)
		}
	}

	rec := httptest.NewRecorder()
	srv.ManagementHandler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "Report BADPLAN: decode_proj") {
		t.Fatalf("management page missing Report BADPLAN link (status=%d)", rec.Code)
	}

	if _, err := client.FreeFunctions(ctx, &pb.FreeFunctionsRequest{SessionId: sid, Handles: []uint64{fnHandle}}); err != nil {
		t.Fatalf("FreeFunctions: %v", err)
	}
	if _, ok := srv.functionPlans.Get(functionPlanKey{sessionID: sid, handle: fnHandle}); ok {
		t.Fatalf("plan not evicted on FreeFunctions")
	}

	defResp2, err := client.DefineFunction(ctx, &pb.DefineFunctionRequest{SessionId: sid, Name: "decode_proj_2"})
	if err != nil {
		t.Fatalf("DefineFunction(2): %v", err)
	}
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}
	if _, ok := srv.functionPlans.Get(functionPlanKey{sessionID: sid, handle: defResp2.GetHandle()}); ok {
		t.Fatalf("plan not evicted on CloseSession")
	}
}

func TestResolveSessionMachineRooflineAndHBM(t *testing.T) {
	cases := []struct {
		accelerator string
		device      string
		wantMachine string
		wantAccel   string
		wantHBMGBps float64
		wantBF16    float64
		wantHBM     int64
	}{
		{"tpu-v5-lite-podslice", "tpu:0", "ct5lp-hightpu-1t", "Cloud TPU v5e", 819, 197, 16 << 30},
		{"tpu-v5-lite-podslice:2x2", "tpu:0", "ct5lp-hightpu-4t", "Cloud TPU v5e", 819, 197, 16 << 30},
		{"tpu-v5-lite-podslice:2x4", "tpu:0", "ct5lp-hightpu-8t", "Cloud TPU v5e", 819, 197, 16 << 30},
		{"tpu-v5-lite-device", "tpu:0", "ct5lp-hightpu-1t", "Cloud TPU v5e", 819, 197, 16 << 30},
		{"tpu-v6e-slice", "tpu:0", "ct6e-standard-1t", "Cloud TPU v6e", 1600, 918, 32 << 30},
		{"tpu-v6e-slice:2x2", "tpu:0", "ct6e-standard-4t", "Cloud TPU v6e", 1600, 918, 32 << 30},
		{"tpu-v6e-slice:2x4", "tpu:0", "ct6e-standard-8t", "Cloud TPU v6e", 1600, 918, 32 << 30},
		{"nvidia-l4", "cuda:0", "g2-standard-8", "NVIDIA L4", 258, 121, 23659151360},
		{"nvidia-tesla-a100", "cuda:0", "a2-highgpu-1g", "NVIDIA A100-SXM4-40GB", 1555, 312, 40 << 30},
		{"nvidia-a100-80gb", "cuda:0", "", "cuda", 0, 0, 80 << 30},
		{"nvidia-h200-141gb", "cuda:0", "", "cuda", 0, 0, 141 << 30},
		{"NVIDIA-H200-141GB", "cuda:0", "", "cuda", 0, 0, 141 << 30},
		{"TPU-V5-LITE-DEVICE:4x4", "tpu:0", "", "tpu", 0, 0, 0},
		{"tpu-v5-lite-podslice", "cpu", "", "cpu", 0, 0, 0},
		{"mac-m4-pro", "mps:0", "mac-m4-pro", "Apple M4 Pro GPU", 273, 17, 51539607552},
		{"apple-m4-pro", "mps", "mac-m4-pro", "Apple M4 Pro GPU", 273, 17, 51539607552},
		{"nvidia-l4", "mps:0", "", "mps", 0, 0, 0},
	}
	for _, tc := range cases {
		srv := &Server{accelerator: tc.accelerator}
		rs := resolvedWorkerSession{device: tc.device}
		gotMachine := ""
		if m := srv.resolveSessionMachine(rs); m != nil {
			gotMachine = m.Name
		}
		if gotMachine != tc.wantMachine {
			t.Errorf("%s (%s): resolveSessionMachine = %q, want %q", tc.accelerator, tc.device, gotMachine, tc.wantMachine)
		}
		accel, hw := srv.resolveRooflineHardware(rs)
		if accel != tc.wantAccel || hw.HBMGBps != tc.wantHBMGBps || hw.BF16TFLOPS != tc.wantBF16 {
			t.Errorf("%s (%s): resolveRooflineHardware = (%q, %+v), want (%q, HBM=%g BF16=%g)",
				tc.accelerator, tc.device, accel, hw, tc.wantAccel, tc.wantHBMGBps, tc.wantBF16)
		}
		if gotHBM := srv.resolveAcceleratorMemoryBytes(rs); gotHBM != tc.wantHBM {
			t.Errorf("%s (%s): resolveAcceleratorMemoryBytes = %d, want %d", tc.accelerator, tc.device, gotHBM, tc.wantHBM)
		}
	}

	// DeviceProperties from an Apple Silicon MPS worker resolves mac-m4-pro roofline
	// and preserves the reported unified memory budget even without s.accelerator.
	mpsSrv := &Server{}
	mpsRS := resolvedWorkerSession{
		device: "mps:0",
		deviceProperties: &pb.DeviceProperties{
			Name:             "Apple M4 Pro GPU",
			TotalMemoryBytes: 36 << 30,
			IsIntegrated:     true,
		},
	}
	if m := mpsSrv.resolveSessionMachine(mpsRS); m == nil || m.Name != "mac-m4-pro" {
		t.Fatalf("MPS DeviceProperties resolveSessionMachine = %v, want mac-m4-pro", m)
	}
	if accel, hw := mpsSrv.resolveRooflineHardware(mpsRS); accel != "Apple M4 Pro GPU" || hw.HBMGBps != 273 || hw.BF16TFLOPS != 17 {
		t.Fatalf("MPS DeviceProperties resolveRooflineHardware = (%q, %+v), want (Apple M4 Pro GPU, HBM=273 BF16=17)", accel, hw)
	}
	if got := mpsSrv.resolveAcceleratorMemoryBytes(mpsRS); got != 36<<30 {
		t.Fatalf("MPS DeviceProperties resolveAcceleratorMemoryBytes = %d, want %d", got, int64(36<<30))
	}
}
