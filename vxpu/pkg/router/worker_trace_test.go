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
	"os"
	"path/filepath"
	"strings"
	"testing"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func readTraceArtifact(t *testing.T, path string) *pb.FunctionTraceArtifact {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile(%s): %v", path, err)
	}
	var artifact pb.FunctionTraceArtifact
	if err := (protojson.UnmarshalOptions{DiscardUnknown: false}).Unmarshal(data, &artifact); err != nil {
		t.Fatalf("protojson.Unmarshal(%s): %v\n%s", path, err, string(data))
	}
	return &artifact
}

func listTraceJSONFiles(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir(%s): %v", dir, err)
	}
	var paths []string
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".json") {
			paths = append(paths, filepath.Join(dir, entry.Name()))
		}
	}
	return paths
}

func TestFunctionTraceCapture_RewrittenDefineAndGetSessionStats(t *testing.T) {
	ctx := t.Context()
	traceDir := filepath.Join(t.TempDir(), "traces")

	worker := newFakeTensorWorker()
	worker.deviceProps = &pb.DeviceProperties{
		Name:             "NVIDIA L4",
		Major:            8,
		Minor:            9,
		TotalMemoryBytes: 24 << 30,
	}
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})
	routerSrv := NewServer(nil, "", "", "nvidia-l4")
	routerSrv.UseLocalAgent(agentAddr)
	routerSrv.UseFunctionTraceDir(traceDir)
	client := startRouterGRPC(t, routerSrv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()

	prov := &pb.FunctionProvenance{
		ModulePaths:     []string{"layers.0", "layers.0.post_norm"},
		ModuleTypes:     []string{"DecoderLayer", "RMSNorm"},
		SourceLocations: []string{"model.py:10", "model.py:11"},
		Modules: []*pb.ModuleScope{
			{ParentId: 0, PathId: 1, TypeId: 1},
			{ParentId: 1, PathId: 2, TypeId: 2},
		},
		Entries: []*pb.OpProvenance{
			{ModuleId: 1, SourceId: 1},
			{ModuleId: 2, SourceId: 2},
		},
	}

	req := baseAddRMSNormReq()
	req.SessionId = sid
	req.Compile = true
	req.CompileMode = "reduce-overhead"
	req.Provenance = prov
	req.Ops[0].ProvenanceId = 1
	req.Ops[1].ProvenanceId = 2
	req.Ops[2].ProvenanceId = 1
	origReq := proto.CloneOf(req)

	defResp, err := client.DefineFunction(ctx, req)
	if err != nil {
		t.Fatalf("DefineFunction: %v", err)
	}
	if defResp.GetHandle() == 0 {
		t.Fatalf("DefineFunction returned handle 0, want non-zero")
	}

	files := listTraceJSONFiles(t, traceDir)
	if len(files) != 1 {
		t.Fatalf("got %d trace files (%v), want 1", len(files), files)
	}

	artifact := readTraceArtifact(t, files[0])
	if artifact.GetSessionId() != sid || artifact.GetFunctionHandle() != defResp.GetHandle() || artifact.GetName() != "residual_norm" {
		t.Fatalf("identity = (%q, %d, %q), want (%q, %d, %q)", artifact.GetSessionId(), artifact.GetFunctionHandle(), artifact.GetName(), sid, defResp.GetHandle(), "residual_norm")
	}
	if artifact.GetDevice() != "cuda:0" || artifact.GetHardware() != "NVIDIA L4" {
		t.Fatalf("device/hardware = (%q, %q), want (%q, %q)", artifact.GetDevice(), artifact.GetHardware(), "cuda:0", "NVIDIA L4")
	}
	if !proto.Equal(artifact.GetDeviceProperties(), worker.deviceProps) {
		t.Fatalf("device_properties = %v, want %v", artifact.GetDeviceProperties(), worker.deviceProps)
	}
	if !artifact.GetCompile() || artifact.GetCompileMode() != "reduce-overhead" {
		t.Fatalf("compile/mode = (%v, %q), want (true, reduce-overhead)", artifact.GetCompile(), artifact.GetCompileMode())
	}
	if artifact.GetCapturedAt() == "" || artifact.GetStatsUpdatedAt() != "" || artifact.GetStats() != nil {
		t.Fatalf("timestamps/stats before GetSessionStats = (%q, %q, %v)", artifact.GetCapturedAt(), artifact.GetStatsUpdatedAt(), artifact.GetStats())
	}
	if !proto.Equal(artifact.GetPreRewrite(), origReq) {
		t.Fatalf("pre_rewrite mismatch:\ngot:  %v\nwant: %v", artifact.GetPreRewrite(), origReq)
	}
	if len(artifact.GetPostRewrite().GetOps()) != 2 || artifact.GetPostRewrite().GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp {
		t.Fatalf("post_rewrite ops = %v, want fused %s", artifact.GetPostRewrite().GetOps(), fusedAddRMSNormWorkerOp)
	}
	if len(artifact.GetPostRewrite().GetSlotMeta()) != len(origReq.GetSlotMeta()) {
		t.Fatalf("post_rewrite slot_meta len = %d, want %d", len(artifact.GetPostRewrite().GetSlotMeta()), len(origReq.GetSlotMeta()))
	}
	if !proto.Equal(artifact.GetPostRewrite().GetProvenance(), prov) {
		t.Fatalf("post_rewrite provenance not preserved: got %v, want %v", artifact.GetPostRewrite().GetProvenance(), prov)
	}
	if len(artifact.GetRewrites()) != 1 || artifact.GetRewrites()[0].GetRule() != fusedAddRMSNormRuleName || artifact.GetRewrites()[0].GetAppliedCount() != 1 {
		t.Fatalf("rewrites = %v, want [{rule:%q applied_count:1}]", artifact.GetRewrites(), fusedAddRMSNormRuleName)
	}

	workerStats := &pb.FunctionStatsInfo{
		Handle:        defResp.GetHandle(),
		Name:          "residual_norm",
		CallCount:     11,
		TotalMs:       525.0,
		MeanMs:        47.727,
		LastMs:        2.4,
		CompileMs:     500.0,
		WarmCallCount: 10,
		WarmTotalMs:   25.0,
		WarmMeanMs:    2.5,
	}
	worker.mu.Lock()
	worker.statsResp[sid] = &pb.GetSessionStatsResponse{
		SessionId:     sid,
		Device:        "cuda:0",
		LiveFunctions: 1,
		Functions:     []*pb.FunctionStatsInfo{workerStats},
	}
	worker.mu.Unlock()

	if _, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid}); err != nil {
		t.Fatalf("GetSessionStats: %v", err)
	}

	wantStats := proto.CloneOf(workerStats)
	wantStats.PlanVariant = planVariantRewritten
	updated := readTraceArtifact(t, files[0])
	if !proto.Equal(updated.GetStats(), wantStats) {
		t.Fatalf("stats after GetSessionStats:\ngot:  %v\nwant: %v", updated.GetStats(), wantStats)
	}
	if updated.GetStatsUpdatedAt() == "" {
		t.Fatalf("stats_updated_at is empty after GetSessionStats")
	}
	if !proto.Equal(updated.GetPreRewrite(), origReq) {
		t.Fatalf("pre_rewrite altered after stats update")
	}
}

func TestFunctionTraceCapture_RecordsStatsOnCloseSession(t *testing.T) {
	ctx := t.Context()
	traceDir := filepath.Join(t.TempDir(), "traces")

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})
	routerSrv := NewServer(nil, "", "", "nvidia-l4")
	routerSrv.UseLocalAgent(agentAddr)
	routerSrv.UseFunctionTraceDir(traceDir)
	client := startRouterGRPC(t, routerSrv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cpu"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()

	req := baseAddRMSNormReq()
	req.SessionId = sid
	req.Name = "unfused_cpu"
	defResp, err := client.DefineFunction(ctx, req)
	if err != nil {
		t.Fatalf("DefineFunction: %v", err)
	}

	workerStats := &pb.FunctionStatsInfo{
		Handle:        defResp.GetHandle(),
		Name:          "unfused_cpu",
		CallCount:     5,
		CompileMs:     12.5,
		WarmCallCount: 4,
		WarmTotalMs:   8.0,
		WarmMeanMs:    2.0,
		LastMs:        1.9,
	}
	worker.mu.Lock()
	worker.statsResp[sid] = &pb.GetSessionStatsResponse{
		SessionId:     sid,
		Device:        "cpu",
		LiveFunctions: 1,
		Functions:     []*pb.FunctionStatsInfo{workerStats},
	}
	worker.mu.Unlock()

	// Closing the session without an explicit GetSessionStats call still flushes final stats.
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}

	files := listTraceJSONFiles(t, traceDir)
	if len(files) != 1 {
		t.Fatalf("got %d trace files (%v), want 1", len(files), files)
	}
	artifact := readTraceArtifact(t, files[0])
	if artifact.GetHardware() != "" {
		t.Fatalf("CPU session hardware = %q, want empty", artifact.GetHardware())
	}
	if len(artifact.GetRewrites()) != 0 {
		t.Fatalf("rewrites on CPU = %v, want empty", artifact.GetRewrites())
	}
	if !proto.Equal(artifact.GetPreRewrite(), artifact.GetPostRewrite()) {
		t.Fatalf("unrewritten pre_rewrite and post_rewrite differ")
	}
	wantStats := proto.CloneOf(workerStats)
	wantStats.PlanVariant = planVariantBaseline
	if !proto.Equal(artifact.GetStats(), wantStats) {
		t.Fatalf("stats after CloseSession:\ngot:  %v\nwant: %v", artifact.GetStats(), wantStats)
	}
	if tracer := routerSrv.functionTracer.Load(); tracer == nil || tracer.hasSession(sid) {
		t.Fatalf("closed session %q still tracked in memory", sid)
	}
}

func TestFunctionTraceCapture_DisabledPerformsNoWrites(t *testing.T) {
	ctx := t.Context()
	unusedDir := filepath.Join(t.TempDir(), "should-not-exist")

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})
	routerSrv := NewServer(nil, "", "", "nvidia-l4")
	routerSrv.UseLocalAgent(agentAddr)
	// Leaving capture disabled (default) must write nothing and skip stats probes on close.
	client := startRouterGRPC(t, routerSrv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	req := baseAddRMSNormReq()
	req.SessionId = sess.GetSessionId()
	if _, err := client.DefineFunction(ctx, req); err != nil {
		t.Fatalf("DefineFunction: %v", err)
	}
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sess.GetSessionId()}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}

	if worker.callCount("GetSessionStats") != 0 {
		t.Fatalf("GetSessionStats called %d times with capture disabled, want 0", worker.callCount("GetSessionStats"))
	}
	if len(worker.definedReqs) != 1 || worker.definedReqs[0].GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp {
		t.Fatalf("existing fusion behavior changed when capture disabled: %v", worker.definedReqs)
	}
	if _, err := os.Stat(unusedDir); !os.IsNotExist(err) {
		t.Fatalf("unexpected directory state for %s: %v", unusedDir, err)
	}

	// Enabling and then disabling with an empty string also stops all writes.
	routerSrv.UseFunctionTraceDir(unusedDir)
	routerSrv.UseFunctionTraceDir("")
	sess2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession(2): %v", err)
	}
	req2 := baseAddRMSNormReq()
	req2.SessionId = sess2.GetSessionId()
	if _, err := client.DefineFunction(ctx, req2); err != nil {
		t.Fatalf("DefineFunction(2): %v", err)
	}
	if _, err := os.Stat(unusedDir); !os.IsNotExist(err) {
		t.Fatalf("trace directory created after disabling capture: %v", err)
	}
}

func TestFunctionTraceCapture_FailedDefineWritesNoArtifact(t *testing.T) {
	ctx := t.Context()
	traceDir := filepath.Join(t.TempDir(), "traces")

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})
	routerSrv := NewServer(nil, "", "", "")
	routerSrv.UseLocalAgent(agentAddr)
	routerSrv.UseFunctionTraceDir(traceDir)
	client := startRouterGRPC(t, routerSrv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	worker.setNextError("DefineFunction", status.Error(codes.InvalidArgument, "bad op graph"))
	req := baseAddRMSNormReq()
	req.SessionId = sess.GetSessionId()
	if _, err := client.DefineFunction(ctx, req); status.Code(err) != codes.InvalidArgument {
		t.Fatalf("DefineFunction err = %v, want InvalidArgument", err)
	}
	if _, err := os.Stat(traceDir); !os.IsNotExist(err) {
		t.Fatalf("trace directory should not be created when DefineFunction fails: %v", err)
	}
}

func TestFunctionTraceCapture_SanitizesPathsAndAvoidsCollisions(t *testing.T) {
	dir := t.TempDir()
	capture := newFunctionTraceCapture(dir)

	p1 := capture.artifactPath("../escape/a:b", 1, "../../fn/name")
	p2 := capture.artifactPath("../escape/a_b", 1, "../../fn/name")
	if filepath.Dir(p1) != dir || filepath.Dir(p2) != dir {
		t.Fatalf("paths escaped trace dir %s: %q, %q", dir, p1, p2)
	}
	if p1 == p2 {
		t.Fatalf("distinct session IDs collided on path %q", p1)
	}
}

func TestFunctionTraceCapture_NonCPUAcceleratorFallbackAndEvictionCleanup(t *testing.T) {
	ctx := t.Context()
	traceDir := filepath.Join(t.TempDir(), "traces")

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})
	routerSrv := NewServer(nil, "", "", "nvidia-l4")
	routerSrv.UseLocalAgent(agentAddr)
	routerSrv.UseFunctionTraceDir(traceDir)
	client := startRouterGRPC(t, routerSrv)

	// Non-CPU device with nil DeviceProperties falls back to s.accelerator.
	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()
	req := baseAddRMSNormReq()
	req.SessionId = sid
	defResp, err := client.DefineFunction(ctx, req)
	if err != nil {
		t.Fatalf("DefineFunction: %v", err)
	}

	files := listTraceJSONFiles(t, traceDir)
	if len(files) != 1 {
		t.Fatalf("got %d trace files (%v), want 1", len(files), files)
	}
	artifact := readTraceArtifact(t, files[0])
	if artifact.GetHardware() != "nvidia-l4" {
		t.Fatalf("non-CPU hardware fallback = %q, want %q", artifact.GetHardware(), "nvidia-l4")
	}

	// Removing the artifact externally before GetSessionStats skips quietly without recreating it.
	if err := os.Remove(files[0]); err != nil {
		t.Fatalf("Remove(%s): %v", files[0], err)
	}
	worker.mu.Lock()
	worker.statsResp[sid] = &pb.GetSessionStatsResponse{
		SessionId:     sid,
		Device:        "cuda:0",
		LiveFunctions: 1,
		Functions:     []*pb.FunctionStatsInfo{{Handle: defResp.GetHandle(), Name: req.GetName(), CallCount: 3}},
	}
	worker.mu.Unlock()
	if _, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid}); err != nil {
		t.Fatalf("GetSessionStats after external remove: %v", err)
	}
	if _, err := os.Stat(files[0]); !os.IsNotExist(err) {
		t.Fatalf("externally removed artifact was recreated: %v", err)
	}

	// Evicting sessions for the endpoint releases trace tracking.
	routerSrv.pruneWorkerSessionsForEndpoint(ctx, agentAddr, workerAddr)
	tracer := routerSrv.functionTracer.Load()
	if tracer == nil || tracer.hasSession(sid) {
		t.Fatalf("session %q still tracked after pruneWorkerSessionsForEndpoint", sid)
	}

	// Serving session resets release trace tracking for that model key prefix.
	tracer.recordDefine(ctx, &pb.FunctionTraceArtifact{SessionId: "model-k:s1", FunctionHandle: 1, Name: "decode"}, nil)
	if !tracer.hasSession("model-k:s1") {
		t.Fatalf("expected serving session model-k:s1 to be tracked")
	}
	routerSrv.resetInstanceMetrics("model-k")
	if tracer.hasSession("model-k:s1") {
		t.Fatalf("serving session model-k:s1 still tracked after resetInstanceMetrics")
	}
}

func TestFunctionTraceCapture_SkipsInsertWhenSessionReleasedBeforeInsert(t *testing.T) {
	ctx := t.Context()
	traceDir := filepath.Join(t.TempDir(), "traces")

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})
	routerSrv := NewServer(nil, "", "", "nvidia-l4")
	routerSrv.UseLocalAgent(agentAddr)
	routerSrv.UseFunctionTraceDir(traceDir)
	client := startRouterGRPC(t, routerSrv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()
	rs, err := routerSrv.resolveWorkerSession(ctx, sid)
	if err != nil {
		t.Fatalf("resolveWorkerSession: %v", err)
	}

	// Simulate CloseSession or eviction releasing the session while DefineFunction
	// or writeArtifact is still in flight.
	routerSrv.deleteCachedWorkerSession(sid)

	tracer := routerSrv.functionTracer.Load()
	req := baseAddRMSNormReq()
	req.SessionId = sid
	routerSrv.recordDefineFunctionTrace(ctx, tracer, sid, rs, req, req, nil, &pb.DefineFunctionResponse{Handle: 7})

	if tracer.hasSession(sid) {
		t.Fatalf("released worker session %q was re-inserted into functionTraceCapture", sid)
	}
	if files := listTraceJSONFiles(t, traceDir); len(files) != 1 {
		t.Fatalf("got %d trace files (%v), want 1 initial artifact written on disk", len(files), files)
	}

	// Verify the same guard for a serving session released before insert.
	routerSrv.recordInstanceSession("model-race", "s1")
	servingRS := resolvedWorkerSession{
		backendSessionID: "s1",
		servingModelKey:  "model-race",
		device:           "cuda:0",
		isServingSession: true,
	}
	routerSrv.removeInstanceSession("model-race", "s1")
	servingSID := "model-race:s1"
	servingReq := baseAddRMSNormReq()
	servingReq.SessionId = servingSID
	routerSrv.recordDefineFunctionTrace(ctx, tracer, servingSID, servingRS, servingReq, servingReq, nil, &pb.DefineFunctionResponse{Handle: 8})

	if tracer.hasSession(servingSID) {
		t.Fatalf("released serving session %q was re-inserted into functionTraceCapture", servingSID)
	}
}
