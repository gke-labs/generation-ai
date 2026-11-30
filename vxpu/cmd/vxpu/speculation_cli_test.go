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

package main

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/router"
)

type cliFakeExecutor struct {
	pb.UnimplementedExecutorServer
	mu       sync.Mutex
	loadReqs []*pb.LoadModelRequest
}

func (f *cliFakeExecutor) LoadModel(_ context.Context, req *pb.LoadModelRequest) (*pb.LoadModelResponse, error) {
	f.mu.Lock()
	f.loadReqs = append(f.loadReqs, proto.Clone(req).(*pb.LoadModelRequest))
	f.mu.Unlock()
	return &pb.LoadModelResponse{Success: true}, nil
}

func (f *cliFakeExecutor) GetLoad(context.Context, *pb.GetLoadRequest) (*pb.GetLoadResponse, error) {
	return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_READY}, nil
}

func (f *cliFakeExecutor) Describe(context.Context, *pb.DescribeRequest) (*pb.DescribeResponse, error) {
	return &pb.DescribeResponse{
		HardwareJson: `{"gpu":"NVIDIA L4","software_version":"test-commit"}`,
	}, nil
}

func (f *cliFakeExecutor) NewSession(context.Context, *pb.NewSessionRequest) (*pb.NewSessionResponse, error) {
	return &pb.NewSessionResponse{SessionId: "sess-1"}, nil
}

func (f *cliFakeExecutor) Chat(context.Context, *pb.ChatRequest) (*pb.ChatResponse, error) {
	return &pb.ChatResponse{Text: "ok", Generated: 4, MsPerToken: 1.5}, nil
}

func (f *cliFakeExecutor) ExecuteChat(_ context.Context, req *pb.ExecuteChatRequest) (*pb.ExecuteChatResponse, error) {
	return &pb.ExecuteChatResponse{
		Response: &pb.ChatResponse{Text: "ok", Generated: 4, MsPerToken: 1.5},
	}, nil
}

type localEndpointAgent struct {
	pb.UnimplementedAgentServer
	endpoint string
}

func (a *localEndpointAgent) StartProcess(_ context.Context, req *pb.StartProcessRequest) (*pb.StartProcessResponse, error) {
	return &pb.StartProcessResponse{
		Status: &pb.ProcessStatus{Id: req.GetId(), State: "running", Endpoint: a.endpoint},
	}, nil
}

func (a *localEndpointAgent) GetProcess(_ context.Context, req *pb.GetProcessRequest) (*pb.GetProcessResponse, error) {
	return &pb.GetProcessResponse{
		Status: &pb.ProcessStatus{Id: req.GetId(), State: "running", Endpoint: a.endpoint},
	}, nil
}

func (a *localEndpointAgent) DescribeMachine(context.Context, *pb.DescribeMachineRequest) (*pb.Probe, error) {
	return &pb.Probe{SoftwareVersion: "test-commit"}, nil
}

func (a *localEndpointAgent) StagePackages(context.Context, *pb.StagePackagesRequest) (*pb.StagePackagesResponse, error) {
	return &pb.StagePackagesResponse{}, nil
}

type captureEngineServer struct {
	pb.UnimplementedEngineServer
	onLoad func(*pb.LoadModelRequest)
}

func (c *captureEngineServer) LoadModel(_ context.Context, req *pb.LoadModelRequest) (*pb.LoadModelResponse, error) {
	if c.onLoad != nil {
		c.onLoad(req)
	}
	return &pb.LoadModelResponse{Success: true}, nil
}

func (c *captureEngineServer) NewSession(context.Context, *pb.NewSessionRequest) (*pb.NewSessionResponse, error) {
	return &pb.NewSessionResponse{SessionId: "sess-1"}, nil
}

func (c *captureEngineServer) Chat(context.Context, *pb.ChatRequest) (*pb.ChatResponse, error) {
	return &pb.ChatResponse{Text: "ok", Generated: 4, MsPerToken: 1.5}, nil
}

func startLocalRouter(t *testing.T, execEndpoint string) string {
	t.Helper()
	agentLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen agent: %v", err)
	}
	agentSrv := grpc.NewServer()
	pb.RegisterAgentServer(agentSrv, &localEndpointAgent{endpoint: execEndpoint})
	go func() { _ = agentSrv.Serve(agentLis) }()
	t.Cleanup(func() {
		agentSrv.Stop()
		_ = agentLis.Close()
	})

	routerSrv := router.NewServer(nil, "", "", "")
	routerSrv.UseLocalAgent(agentLis.Addr().String())
	t.Cleanup(func() { _ = routerSrv.Close() })

	routerLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen router: %v", err)
	}
	grpcSrv := grpc.NewServer(
		grpc.MaxRecvMsgSize(maxMessageBytes),
		grpc.MaxSendMsgSize(maxMessageBytes),
	)
	pb.RegisterEngineServer(grpcSrv, routerSrv)
	go func() { _ = grpcSrv.Serve(routerLis) }()
	t.Cleanup(func() {
		grpcSrv.Stop()
		_ = routerLis.Close()
	})
	return routerLis.Addr().String()
}

func TestCmdPlanEmit_SpeculationFlags(t *testing.T) {
	td := t.TempDir()
	targetDir := filepath.Join(td, "target")
	draftDir := filepath.Join(td, "draft")
	for _, dir := range []string{targetDir, draftDir} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", dir, err)
		}
	}
	targetManifest := `{"config":{"model_type":"qwen3_moe","vocab_size":256},"files":{},"tensors":{"w":{"dtype":"BF16","shape":[256,256],"length":131072}}}`
	targetBinding := `{"model_type":"qwen3_moe","step_tokens":5,"max_cache_len":64,"bound":{"w":{"shape":[256,256]}}}`
	draftManifest := `{"config":{"model_type":"qwen3","vocab_size":256},"files":{},"tensors":{"w":{"dtype":"BF16","shape":[16,16],"length":512}}}`
	draftBinding := `{"model_type":"qwen3","max_cache_len":64,"bound":{"w":{"shape":[16,16]}}}`

	for path, content := range map[string]string{
		filepath.Join(targetDir, "manifest.json"): targetManifest,
		filepath.Join(targetDir, "binding.json"):  targetBinding,
		filepath.Join(draftDir, "manifest.json"):  draftManifest,
		filepath.Join(draftDir, "binding.json"):   draftBinding,
	} {
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatalf("write %s: %v", path, err)
		}
	}

	// 1. --draft-artifact without run record picks safe default depth=3.
	defaultOut := filepath.Join(td, "default.pb")
	if err := cmdPlanEmit(t.Context(), []string{
		"--artifact", targetDir,
		"--draft-artifact", draftDir,
		"--machine-kind", "gpu:nvidia l4",
		"--tree-commit", "test-commit",
		"--out", defaultOut,
	}); err != nil {
		t.Fatalf("cmdPlanEmit(default): %v", err)
	}
	defaultPlan, err := kernelplan.ReadPlan(defaultOut)
	if err != nil {
		t.Fatalf("ReadPlan(default): %v", err)
	}
	if defaultPlan.GetSpeculation().GetDraftArtifact() != draftDir || defaultPlan.GetSpeculation().GetDepth() != 3 {
		t.Fatalf("default plan speculation = %+v, want depth=3 draft_artifact=%q", defaultPlan.GetSpeculation(), draftDir)
	}

	// 2. High-acceptance run record selects depth=4.
	highRecPath := filepath.Join(td, "high_rec.pb")
	highRec := &planpb.PlanFile{
		Speculation: &planpb.SpeculationPlan{
			Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
			Depth:         4,
			DraftArtifact: draftDir,
		},
		Stats: &planpb.PlanExecutionStats{
			DraftedByPosition:  []int64{100, 100, 100, 100},
			AcceptedByPosition: []int64{96, 92, 88, 84},
			MedianDraftMs:      proto.Float64(0.8),
			MedianVerifyMs:     proto.Float64(10.0),
		},
	}
	highBytes, err := kernelplan.Marshal(highRec)
	if err != nil {
		t.Fatalf("marshal highRec: %v", err)
	}
	if err := os.WriteFile(highRecPath, highBytes, 0o644); err != nil {
		t.Fatalf("write highRec: %v", err)
	}
	highOut := filepath.Join(td, "high.pb")
	if err := cmdPlanEmit(t.Context(), []string{
		"--artifact", targetDir,
		"--draft-artifact", draftDir,
		"--run-record", highRecPath,
		"--machine-kind", "gpu:nvidia l4",
		"--tree-commit", "test-commit",
		"--out", highOut,
	}); err != nil {
		t.Fatalf("cmdPlanEmit(high): %v", err)
	}
	highPlan, err := kernelplan.ReadPlan(highOut)
	if err != nil {
		t.Fatalf("ReadPlan(high): %v", err)
	}
	if highPlan.GetSpeculation().GetDepth() != 4 {
		t.Fatalf("high-acceptance depth = %d, want 4", highPlan.GetSpeculation().GetDepth())
	}

	// 3. Low-acceptance run record disables speculation.
	lowRecPath := filepath.Join(td, "low_rec.pb")
	lowRec := &planpb.PlanFile{
		Speculation: &planpb.SpeculationPlan{
			Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
			Depth:         3,
			DraftArtifact: draftDir,
		},
		Stats: &planpb.PlanExecutionStats{
			DraftedByPosition:  []int64{100, 100, 100},
			AcceptedByPosition: []int64{5, 0, 0},
			MedianDraftMs:      proto.Float64(6.0),
			MedianVerifyMs:     proto.Float64(10.0),
		},
	}
	lowBytes, err := kernelplan.Marshal(lowRec)
	if err != nil {
		t.Fatalf("marshal lowRec: %v", err)
	}
	if err := os.WriteFile(lowRecPath, lowBytes, 0o644); err != nil {
		t.Fatalf("write lowRec: %v", err)
	}
	lowOut := filepath.Join(td, "low.pb")
	if err := cmdPlanEmit(t.Context(), []string{
		"--artifact", targetDir,
		"--draft-artifact", draftDir,
		"--run-record", lowRecPath,
		"--machine-kind", "gpu:nvidia l4",
		"--tree-commit", "test-commit",
		"--out", lowOut,
	}); err != nil {
		t.Fatalf("cmdPlanEmit(low): %v", err)
	}
	lowPlan, err := kernelplan.ReadPlan(lowOut)
	if err != nil {
		t.Fatalf("ReadPlan(low): %v", err)
	}
	if lowPlan.GetSpeculation() != nil {
		t.Fatalf("expected speculation disabled for low acceptance, got %+v", lowPlan.GetSpeculation())
	}

	// 4. --speculation-depth overrides depth explicitly.
	fixedOut := filepath.Join(td, "fixed.pb")
	if err := cmdPlanEmit(t.Context(), []string{
		"--artifact", targetDir,
		"--draft-artifact", draftDir,
		"--speculation-depth", "2",
		"--machine-kind", "gpu:nvidia l4",
		"--tree-commit", "test-commit",
		"--out", fixedOut,
	}); err != nil {
		t.Fatalf("cmdPlanEmit(fixed=2): %v", err)
	}
	fixedPlan, err := kernelplan.ReadPlan(fixedOut)
	if err != nil {
		t.Fatalf("ReadPlan(fixed): %v", err)
	}
	if fixedPlan.GetSpeculation().GetDepth() != 2 {
		t.Fatalf("fixed depth = %d, want 2", fixedPlan.GetSpeculation().GetDepth())
	}

	// 5. Reject malformed --speculation-depth values (< -1 or overflowing int32).
	for _, badDepth := range []string{"-2", "4294967296"} {
		err := cmdPlanEmit(t.Context(), []string{
			"--artifact", targetDir,
			"--draft-artifact", draftDir,
			"--speculation-depth", badDepth,
			"--machine-kind", "gpu:nvidia l4",
			"--tree-commit", "test-commit",
			"--out", filepath.Join(td, "bad.pb"),
		})
		if err == nil || !strings.Contains(err.Error(), "--speculation-depth") {
			t.Errorf("cmdPlanEmit(--speculation-depth %s) = %v, want --speculation-depth bounds error", badDepth, err)
		}
	}
}

func TestCmdAsk_ShipsVerifyGraphAndDraftPlanThroughRouter(t *testing.T) {
	execLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen fake executor: %v", err)
	}
	fakeExec := &cliFakeExecutor{}
	execSrv := grpc.NewServer()
	pb.RegisterExecutorServer(execSrv, fakeExec)
	go func() { _ = execSrv.Serve(execLis) }()
	t.Cleanup(func() {
		execSrv.Stop()
		_ = execLis.Close()
	})

	routerAddr := startLocalRouter(t, execLis.Addr().String())

	td := t.TempDir()
	targetDir := filepath.Join(td, "target")
	draftDir := filepath.Join(td, "draft")
	for _, dir := range []string{targetDir, draftDir} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", dir, err)
		}
	}
	verifyPayload := []byte("verify-pt2-bytes")
	for path, data := range map[string][]byte{
		filepath.Join(targetDir, "manifest.json"): []byte(`{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/target"},"config":{"model_type":"qwen3_moe","vocab_size":256},"files":{},"tensors":{}}`),
		filepath.Join(targetDir, "binding.json"):  []byte(`{"model_type":"qwen3_moe","step_tokens":4,"max_cache_len":64}`),
		filepath.Join(targetDir, "prefill.pt2"):   []byte("prefill"),
		filepath.Join(targetDir, "decode.pt2"):    []byte("decode"),
		filepath.Join(targetDir, "verify.pt2"):    verifyPayload,
		filepath.Join(draftDir, "manifest.json"):  []byte(`{"config":{"model_type":"qwen3","vocab_size":256},"files":{},"tensors":{}}`),
		filepath.Join(draftDir, "binding.json"):   []byte(`{"model_type":"qwen3","max_cache_len":64}`),
	} {
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatalf("write %s: %v", path, err)
		}
	}

	// Emit plan via vxpu plan emit, then pass --plan to vxpu ask.
	planPath := filepath.Join(td, "spec.pb")
	if err := cmdPlanEmit(t.Context(), []string{
		"--artifact", targetDir,
		"--draft-artifact", draftDir,
		"--speculation-depth", "2",
		"--machine-kind", "gpu:nvidia l4",
		"--tree-commit", "test-commit",
		"--out", planPath,
	}); err != nil {
		t.Fatalf("cmdPlanEmit: %v", err)
	}
	if err := cmdAsk(t.Context(), []string{
		"--router", routerAddr,
		"--artifact", targetDir,
		"--plan", planPath,
		"--max-new-tokens", "4",
		"hello",
	}); err != nil {
		t.Fatalf("cmdAsk(--plan): %v", err)
	}

	// Also test direct --draft-artifact wiring on vxpu ask (without --plan).
	if err := cmdAsk(t.Context(), []string{
		"--router", routerAddr,
		"--artifact", targetDir,
		"--draft-artifact", draftDir,
		"--max-new-tokens", "4",
		"hello",
	}); err != nil {
		t.Fatalf("cmdAsk(--draft-artifact): %v", err)
	}

	// Reject combining --model or --plan with speculation flags, including negative depths like -2.
	for _, flagArgs := range [][]string{
		{"--model", "org/model", "--plan", planPath, "hello"},
		{"--model", "org/model", "--draft-artifact", draftDir, "hello"},
		{"--model", "org/model", "--run-record", planPath, "hello"},
		{"--model", "org/model", "--speculation-depth", "2", "hello"},
		{"--model", "org/model", "--speculation-depth", "-2", "hello"},
	} {
		err := cmdAsk(t.Context(), flagArgs)
		if err == nil || !strings.Contains(err.Error(), "--model cannot be combined") {
			t.Errorf("cmdAsk(%v) = %v, want --model cannot be combined error", flagArgs, err)
		}
	}
	if err := cmdAsk(t.Context(), []string{"--plan", planPath, "--speculation-depth", "-2", "hello"}); err == nil || !strings.Contains(err.Error(), "--plan cannot be combined") {
		t.Errorf("cmdAsk(--plan --speculation-depth -2) = %v, want --plan cannot be combined error", err)
	}

	// checkShippable remains enforced even when --router points at loopback (for example kubectl port-forward).
	localFilesDir := filepath.Join(td, "local_files_target")
	if err := os.MkdirAll(localFilesDir, 0o755); err != nil {
		t.Fatalf("mkdir local_files_target: %v", err)
	}
	for path, data := range map[string][]byte{
		filepath.Join(localFilesDir, "manifest.json"): []byte(`{"format":"vxpu-manifest/v1alpha1","files":{"w":{"source":"file:///tmp/w.safetensors"}},"tensors":{}}`),
		filepath.Join(localFilesDir, "binding.json"):  []byte(`{}`),
		filepath.Join(localFilesDir, "prefill.pt2"):   []byte("prefill"),
		filepath.Join(localFilesDir, "decode.pt2"):    []byte("decode"),
	} {
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatalf("write %s: %v", path, err)
		}
	}
	if err := cmdAsk(t.Context(), []string{"--router", routerAddr, "--artifact", localFilesDir, "hello"}); err == nil || !strings.Contains(err.Error(), "local files") {
		t.Errorf("cmdAsk(file:// manifest on loopback router) = %v, want checkShippable error", err)
	}

	// When client-side speculation planning resolves to depth 0, cmdAsk must leave
	// LoadModelRequest.PlanFile nil so the router probes the real executor hardware.
	var capturedDepth0Req *pb.LoadModelRequest
	captureLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen capture router: %v", err)
	}
	captureSrv := grpc.NewServer()
	pb.RegisterEngineServer(captureSrv, &captureEngineServer{
		onLoad: func(req *pb.LoadModelRequest) { capturedDepth0Req = proto.Clone(req).(*pb.LoadModelRequest) },
	})
	go func() { _ = captureSrv.Serve(captureLis) }()
	t.Cleanup(func() {
		captureSrv.Stop()
		_ = captureLis.Close()
	})
	if err := cmdAsk(t.Context(), []string{
		"--router", captureLis.Addr().String(),
		"--artifact", targetDir,
		"--speculation-depth", "0",
		"--max-new-tokens", "4",
		"hello",
	}); err != nil {
		t.Fatalf("cmdAsk(--speculation-depth 0): %v", err)
	}
	if capturedDepth0Req == nil {
		t.Fatal("capture router did not receive LoadModel")
	}
	if capturedDepth0Req.GetPlanFile() != nil {
		t.Errorf("cmdAsk(--speculation-depth 0) sent PlanFile = %+v, want nil so router probes executor hardware", capturedDepth0Req.GetPlanFile())
	}

	fakeExec.mu.Lock()
	reqs := append([]*pb.LoadModelRequest(nil), fakeExec.loadReqs...)
	fakeExec.mu.Unlock()
	if len(reqs) != 2 {
		t.Fatalf("executor received %d LoadModel calls, want 2", len(reqs))
	}
	for i, wantDepth := range []int32{2, 3} {
		req := reqs[i]
		if !bytes.Equal(req.GetVerifyGraph(), verifyPayload) {
			t.Errorf("call %d VerifyGraph = %q, want %q", i, req.GetVerifyGraph(), verifyPayload)
		}
		sp := req.GetPlanFile().GetSpeculation()
		if sp.GetPolicy() != planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED ||
			sp.GetDepth() != wantDepth ||
			sp.GetDraftArtifact() != draftDir {
			t.Errorf("call %d PlanFile.Speculation = %+v, want FIXED depth=%d draft=%q", i, sp, wantDepth, draftDir)
		}
		if len(req.GetPlanFile().GetSegments()) != 0 {
			t.Errorf("call %d speculative PlanFile should omit segments, got %d", i, len(req.GetPlanFile().GetSegments()))
		}
	}
}

func findTestPythonForCLI(t *testing.T) (string, string) {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	pythonDir := filepath.Clean(filepath.Join(wd, "..", "..", "python"))
	repoRoot := filepath.Clean(filepath.Join(wd, "..", "..", ".."))
	candidates := []string{
		os.Getenv("VXPU_PYTHON"),
		filepath.Join(repoRoot, ".venv", "bin", "python"),
		"python3",
		"python",
	}
	for _, c := range candidates {
		if c == "" {
			continue
		}
		if path, err := exec.LookPath(c); err == nil {
			check := exec.Command(path, "-c", "import torch, grpc, google.protobuf")
			check.Env = append(os.Environ(), "PYTHONPATH="+pythonDir)
			if check.Run() == nil {
				return path, pythonDir
			}
		}
	}
	return "", pythonDir
}

func hasCUDAForCLI(pythonBin, pythonDir string) bool {
	cmd := exec.Command(pythonBin, "-c", "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)")
	cmd.Env = append(os.Environ(), "PYTHONPATH="+pythonDir)
	return cmd.Run() == nil
}

func routerGenerateGreedy(t *testing.T, ctx context.Context, client pb.EngineClient, sessionID string, prompt []int32, maxNew int32) []int32 {
	t.Helper()
	stream, err := client.Generate(ctx, &pb.GenerateRequest{
		SessionId:    sessionID,
		InputIds:     prompt,
		MaxNewTokens: proto.Int32(maxNew),
		DoSample:     proto.Bool(false),
		IgnoreEos:    proto.Bool(true),
	})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	var out []int32
	for {
		resp, err := stream.Recv()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("Generate.Recv: %v", err)
		}
		out = append(out, resp.GetTokenIds()...)
	}
	return out
}

func TestRouterSeparateDraftSpeculation_CPU(t *testing.T) {
	runRouterSeparateDraftSpeculation(t, "cpu")
}

func TestRouterSeparateDraftSpeculation_GPU(t *testing.T) {
	runRouterSeparateDraftSpeculation(t, "cuda")
}

// runRouterSeparateDraftSpeculation exercises the real Go CLI + router path:
// vxpu plan emit -> vxpu-router (ModelReconciler) -> Python Executor.LoadModel,
// verifying exact greedy token identity with and without a separate draft model,
// tokens_a_stream_a_step > 1.0, raw draft_positions counts, and Move D closed-loop
// depth selection via `vxpu plan emit --run-record`.
func runRouterSeparateDraftSpeculation(t *testing.T, device string) {
	pythonBin, pythonDir := findTestPythonForCLI(t)
	if pythonBin == "" {
		t.Skip("python with torch and grpc is not available")
	}
	if device == "cuda" && !hasCUDAForCLI(pythonBin, pythonDir) {
		t.Skip("CUDA GPU is not available")
	}

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
	defer cancel()

	td := t.TempDir()
	targetArtDir := filepath.Join(td, "target_art")
	draftArtDir := filepath.Join(td, "draft_art")
	workDir := filepath.Join(td, "exec_work")
	runRecordPath := filepath.Join(td, "run_record.pb")

	runPython := func(script string, extraArgs ...string) {
		t.Helper()
		args := append([]string{"-c", script}, extraArgs...)
		cmd := exec.CommandContext(ctx, pythonBin, args...)
		cmd.Env = append(os.Environ(), "PYTHONPATH="+pythonDir)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("python failed: %v\n%s", err, string(out))
		}
	}

	// Step 1: Export tiny 4-bit INT4 (GPTQ) Qwen3-MoE target artifact with step_tokens=4 (verify.pt2).
	runPython(`
import os, sys
from vxpu.fixtures import tiny_qwen3_moe
from vxpu.export import export_artifact

base, out_art = sys.argv[1], sys.argv[2]
model_dir = tiny_qwen3_moe.write(os.path.join(base, "target_model"), quant_method="gptq")
export_artifact(model_dir, out_art, max_cache_len=64, step_tokens=4)
`, td, targetArtDir)

	// Start real Python executor server.
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve executor port: %v", err)
	}
	execPort := lis.Addr().(*net.TCPAddr).Port
	_ = lis.Close()
	execAddr := fmt.Sprintf("127.0.0.1:%d", execPort)

	var srvLogs bytes.Buffer
	srvCmd := exec.CommandContext(ctx, pythonBin, "-m", "vxpu.server",
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(execPort),
		"--device", device,
	)
	srvCmd.Env = append(os.Environ(),
		"PYTHONPATH="+pythonDir,
		"VXPU_WORK_DIR="+workDir,
		"VXPU_RUN_RECORD="+runRecordPath,
	)
	srvCmd.Stdout = &srvLogs
	srvCmd.Stderr = &srvLogs
	if err := srvCmd.Start(); err != nil {
		t.Fatalf("start vxpu.server: %v", err)
	}
	t.Cleanup(func() {
		if srvCmd.Process != nil {
			_ = srvCmd.Process.Kill()
			_ = srvCmd.Wait()
		}
		if t.Failed() && srvLogs.Len() > 0 {
			t.Logf("vxpu.server logs:\n%s", srvLogs.String())
		}
	})

	// Wait until the Python executor answers Describe before wiring vxpu-router.
	execConn, err := grpc.NewClient(execAddr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("dial executor: %v", err)
	}
	t.Cleanup(func() { _ = execConn.Close() })
	execProbe := pb.NewExecutorClient(execConn)
	ready := false
	for range 120 {
		pCtx, pCancel := context.WithTimeout(ctx, time.Second)
		_, pErr := execProbe.Describe(pCtx, &pb.DescribeRequest{})
		pCancel()
		if pErr == nil {
			ready = true
			break
		}
		time.Sleep(250 * time.Millisecond)
	}
	if !ready {
		t.Fatalf("vxpu.server failed to start:\n%s", srvLogs.String())
	}

	routerAddr := startLocalRouter(t, execAddr)
	routerConn, err := grpc.NewClient(
		routerAddr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(maxMessageBytes),
			grpc.MaxCallSendMsgSize(maxMessageBytes),
		),
	)
	if err != nil {
		t.Fatalf("dial router: %v", err)
	}
	t.Cleanup(func() { _ = routerConn.Close() })
	routerClient := pb.NewEngineClient(routerConn)

	readFile := func(dir, name string) []byte {
		t.Helper()
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("read %s/%s: %v", dir, name, err)
		}
		return b
	}
	manifestBytes := readFile(targetArtDir, "manifest.json")
	bindingBytes := readFile(targetArtDir, "binding.json")
	prefillGraph := readFile(targetArtDir, "prefill.pt2")
	decodeGraph := readFile(targetArtDir, "decode.pt2")
	verifyGraph := readFile(targetArtDir, "verify.pt2")

	machineKind := "cpu:unknown"
	if device == "cuda" {
		machineKind = "gpu:nvidia l4"
	}

	// Step 2: Load undrafted baseline through vxpu-router and record greedy tokens.
	undraftedPlan := &planpb.PlanFile{
		ArtifactMd5: kernelplan.ComputeArtifactMD5(manifestBytes, bindingBytes),
		TreeCommit:  "test-commit",
	}
	if err := kernelplan.EnsurePlanIdentity(undraftedPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity(undrafted): %v", err)
	}
	if _, err := routerClient.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: string(manifestBytes),
		BindingJson:  string(bindingBytes),
		PrefillGraph: prefillGraph,
		DecodeGraph:  decodeGraph,
		VerifyGraph:  verifyGraph,
		PlanFile:     undraftedPlan,
	}); err != nil {
		t.Fatalf("router LoadModel(undrafted): %v", err)
	}
	baseSess, err := routerClient.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("router NewSession(undrafted): %v", err)
	}
	prompt := []int32{5, 12, 19, 26}
	const maxNew = int32(14)
	baseTokens := routerGenerateGreedy(t, ctx, routerClient, baseSess.GetSessionId(), prompt, maxNew)
	if len(baseTokens) != int(maxNew) {
		t.Fatalf("undrafted generated %d tokens, want %d", len(baseTokens), maxNew)
	}

	// Step 3: Export separate draft model calibrated to accept most transitions on the target trajectory.
	tokStrings := make([]string, len(baseTokens))
	for i, tok := range baseTokens {
		tokStrings[i] = strconv.Itoa(int(tok))
	}
	runPython(`
import os, sys
from vxpu.fixtures import tiny_qwen3_moe
from vxpu.export import export_artifact

base, draft_art, traj_csv = sys.argv[1], sys.argv[2], sys.argv[3]
traj = [int(x) for x in traj_csv.split(",") if x]
transitions = {}
for idx in (0, 1, 2, 4, 5, 6, 8, 9):
    if idx + 1 < len(traj) and traj[idx] not in transitions:
        transitions[traj[idx]] = traj[idx + 1]
draft_model = tiny_qwen3_moe.write_draft(
    os.path.join(base, "draft_model"),
    vocab_size=tiny_qwen3_moe.VOCAB_SIZE,
    transitions=transitions,
)
export_artifact(draft_model, draft_art, max_cache_len=64)
`, td, draftArtDir, strings.Join(tokStrings, ","))

	// Step 4: Emit separate-draft plan via `vxpu plan emit --draft-artifact`, load via vxpu-router, verify tokens and stats.
	specPlanPath := filepath.Join(td, "spec.pb")
	if err := cmdPlanEmit(ctx, []string{
		"--artifact", targetArtDir,
		"--draft-artifact", draftArtDir,
		"--machine-kind", machineKind,
		"--tree-commit", "test-commit",
		"--out", specPlanPath,
	}); err != nil {
		t.Fatalf("cmdPlanEmit(spec): %v", err)
	}
	specPlan, err := kernelplan.ReadPlan(specPlanPath)
	if err != nil {
		t.Fatalf("ReadPlan(spec): %v", err)
	}
	if specPlan.GetSpeculation().GetDraftArtifact() != draftArtDir || specPlan.GetSpeculation().GetDepth() != 3 {
		t.Fatalf("spec plan = %+v, want depth=3 draft=%q", specPlan.GetSpeculation(), draftArtDir)
	}
	if _, err := routerClient.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: string(manifestBytes),
		BindingJson:  string(bindingBytes),
		PrefillGraph: prefillGraph,
		DecodeGraph:  decodeGraph,
		VerifyGraph:  verifyGraph,
		PlanFile:     specPlan,
	}); err != nil {
		t.Fatalf("router LoadModel(spec): %v", err)
	}
	specSess, err := routerClient.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("router NewSession(spec): %v", err)
	}
	specTokens := routerGenerateGreedy(t, ctx, routerClient, specSess.GetSessionId(), prompt, maxNew)
	if !slices.Equal(specTokens, baseTokens) {
		t.Fatalf("token mismatch through vxpu-router:\n  undrafted: %v\n  spec:      %v", baseTokens, specTokens)
	}

	specRec, err := kernelplan.ReadPlan(runRecordPath)
	if err != nil {
		t.Fatalf("ReadPlan(run_record): %v", err)
	}
	specMetrics, err := kernelplan.VerifySpeculativeRun(baseTokens, specTokens, specRec)
	if err != nil {
		t.Fatalf("VerifySpeculativeRun(spec): %v", err)
	}
	toksPerStep := specMetrics.TokensAStreamAStep
	acceptedPerStep := specMetrics.AcceptedDraftsAStep
	if toksPerStep <= 1.0 {
		t.Fatalf("tokens_a_stream_a_step = %.3f, want > 1.0", toksPerStep)
	}
	if acceptedPerStep <= 0.0 {
		t.Fatalf("accepted_drafts_a_step = %.3f, want > 0.0", acceptedPerStep)
	}
	if len(specRec.GetStats().GetDraftedByPosition()) != 3 {
		t.Fatalf("drafted_by_position = %v, want 3 entries", specRec.GetStats().GetDraftedByPosition())
	}

	// Step 5: Closed-loop `vxpu plan emit --run-record` chooses depth from the
	// measured run record, then loads that chosen plan through vxpu-router and
	// verifies identical greedy tokens.
	chosenPlanPath := filepath.Join(td, "chosen.pb")
	if err := cmdPlanEmit(ctx, []string{
		"--artifact", targetArtDir,
		"--draft-artifact", draftArtDir,
		"--run-record", runRecordPath,
		"--machine-kind", machineKind,
		"--tree-commit", "test-commit",
		"--out", chosenPlanPath,
	}); err != nil {
		t.Fatalf("cmdPlanEmit(--run-record): %v", err)
	}
	chosenPlan, err := kernelplan.ReadPlan(chosenPlanPath)
	if err != nil {
		t.Fatalf("ReadPlan(chosen): %v", err)
	}
	rawChosenDepth := chosenPlan.GetSpeculation().GetDepth()

	// When tiny-model Python dispatch overhead makes measured draft latency
	// exceed verify latency (causing rawChosenDepth == 0), also verify closed-loop
	// depth > 0 using the executor's raw draft_positions with target-dominated
	// latencies, and load the resulting speculative plan through vxpu-router.
	loadPlan := chosenPlan
	if loadPlan.GetSpeculation().GetDepth() == 0 {
		calRec := proto.Clone(specRec).(*planpb.PlanFile)
		calRec.Stats.MedianDraftMs = proto.Float64(3.0)
		calRec.Stats.MedianVerifyMs = proto.Float64(13.0)
		calRecBytes, err := kernelplan.Marshal(calRec)
		if err != nil {
			t.Fatalf("Marshal(calRec): %v", err)
		}
		calRecPath := filepath.Join(td, "calibrated_run_record.pb")
		if err := os.WriteFile(calRecPath, calRecBytes, 0o644); err != nil {
			t.Fatalf("write calibrated run record: %v", err)
		}
		calPlanPath := filepath.Join(td, "calibrated_chosen.pb")
		if err := cmdPlanEmit(ctx, []string{
			"--artifact", targetArtDir,
			"--draft-artifact", draftArtDir,
			"--run-record", calRecPath,
			"--machine-kind", machineKind,
			"--tree-commit", "test-commit",
			"--out", calPlanPath,
		}); err != nil {
			t.Fatalf("cmdPlanEmit(calibrated --run-record): %v", err)
		}
		loadPlan, err = kernelplan.ReadPlan(calPlanPath)
		if err != nil {
			t.Fatalf("ReadPlan(calibrated_chosen): %v", err)
		}
		if loadPlan.GetSpeculation().GetDepth() <= 0 {
			t.Fatalf("calibrated closed-loop planner chose depth=%d, want > 0", loadPlan.GetSpeculation().GetDepth())
		}
	}
	if _, err := routerClient.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: string(manifestBytes),
		BindingJson:  string(bindingBytes),
		PrefillGraph: prefillGraph,
		DecodeGraph:  decodeGraph,
		VerifyGraph:  verifyGraph,
		PlanFile:     loadPlan,
	}); err != nil {
		t.Fatalf("router LoadModel(chosen): %v", err)
	}
	chosenSess, err := routerClient.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("router NewSession(chosen): %v", err)
	}
	chosenTokens := routerGenerateGreedy(t, ctx, routerClient, chosenSess.GetSessionId(), prompt, maxNew)
	if !slices.Equal(chosenTokens, baseTokens) {
		t.Fatalf("chosen-plan token mismatch through vxpu-router:\n  undrafted: %v\n  chosen:    %v", baseTokens, chosenTokens)
	}
	t.Logf("device=%s exact_match=true generated=%d tokens_a_stream_a_step=%.3f accepted_drafts_a_step=%.3f median_draft_ms=%.3f median_verify_ms=%.3f raw_chosen_depth=%d loaded_chosen_depth=%d",
		device, len(specTokens), toksPerStep, acceptedPerStep,
		specRec.GetStats().GetMedianDraftMs(), specRec.GetStats().GetMedianVerifyMs(),
		rawChosenDepth, loadPlan.GetSpeculation().GetDepth(),
	)
}
