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
	"context"
	"encoding/json"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"

	"github.com/gke-labs/generation-ai/vxpu/pkg/agent"
	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/router"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore/weightstoretest"
)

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
	draftProg := kernelplan.ProgramByName(defaultPlan, defaultPlan.GetSpeculation().GetDraftProgram())
	if defaultPlan.GetSpeculation().GetDepth() != 3 || draftProg == nil || draftProg.GetArtifact() != draftDir {
		t.Fatalf("default plan speculation = %+v (draftProg=%+v), want depth=3 draft artifact=%q", defaultPlan.GetSpeculation(), draftProg, draftDir)
	}

	// 2. High-acceptance run record selects depth=4.
	highRecPath := filepath.Join(td, "high_rec.pb")
	highRec := &planpb.PlanFile{
		Speculation: &planpb.SpeculationPlan{
			Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
			Depth:         4,
			VerifyProgram: kernelplan.ProgramNameVerify,
			DraftProgram:  kernelplan.ProgramNameDraft,
		},
		Programs: []*planpb.Program{
			{Name: kernelplan.ProgramNameVerify, Graph: "verify.pt2"},
			{Name: kernelplan.ProgramNameDraft, Graph: "decode.pt2", Artifact: draftDir},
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
			VerifyProgram: kernelplan.ProgramNameVerify,
			DraftProgram:  kernelplan.ProgramNameDraft,
		},
		Programs: []*planpb.Program{
			{Name: kernelplan.ProgramNameVerify, Graph: "verify.pt2"},
			{Name: kernelplan.ProgramNameDraft, Graph: "decode.pt2", Artifact: draftDir},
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

func TestCmdAsk_Validation(t *testing.T) {
	cases := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{name: "missing_prompt", args: []string{"--model", "org/model"}, wantErr: "usage: vxpu ask"},
		{name: "model_with_plan", args: []string{"--model", "org/model", "--plan", "spec.pb", "hello"}, wantErr: "--model cannot be combined"},
		{name: "model_with_goal", args: []string{"--model", "org/model", "--goal", "speed", "hello"}, wantErr: "--model cannot be combined"},
		{name: "model_with_draft_artifact", args: []string{"--model", "org/model", "--draft-artifact", "/tmp/draft", "hello"}, wantErr: "--model cannot be combined"},
		{name: "model_with_run_record", args: []string{"--model", "org/model", "--run-record", "run.json", "hello"}, wantErr: "--model cannot be combined"},
		{name: "model_with_speculation_depth", args: []string{"--model", "org/model", "--speculation-depth", "2", "hello"}, wantErr: "--model cannot be combined"},
		{name: "model_with_negative_depth", args: []string{"--model", "org/model", "--speculation-depth", "-2", "hello"}, wantErr: "--model cannot be combined"},
		{name: "plan_with_goal", args: []string{"--plan", "spec.pb", "--goal", "speed", "hello"}, wantErr: "set either --plan or --goal"},
		{name: "plan_with_draft_artifact", args: []string{"--plan", "spec.pb", "--draft-artifact", "/tmp/draft", "hello"}, wantErr: "--plan cannot be combined"},
		{name: "plan_with_run_record", args: []string{"--plan", "spec.pb", "--run-record", "run.json", "hello"}, wantErr: "--plan cannot be combined"},
		{name: "plan_with_speculation_depth", args: []string{"--plan", "spec.pb", "--speculation-depth", "2", "hello"}, wantErr: "--plan cannot be combined"},
		{name: "plan_with_negative_depth", args: []string{"--plan", "spec.pb", "--speculation-depth", "-2", "hello"}, wantErr: "--plan cannot be combined"},
		{name: "negative_speculation_depth", args: []string{"--speculation-depth", "-2", "hello"}, wantErr: "--speculation-depth"},
		{name: "overflow_speculation_depth", args: []string{"--speculation-depth", "4294967296", "hello"}, wantErr: "--speculation-depth"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := cmdAsk(t.Context(), tc.args)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("cmdAsk(%v) = %v, want substring %q", tc.args, err, tc.wantErr)
			}
		})
	}

	if err := checkShippable([]byte(`{"format":"vxpu-manifest/v1alpha1","files":{"w":{"source":"file:///tmp/w.safetensors"}},"tensors":{}}`)); err == nil || !strings.Contains(err.Error(), "local files") {
		t.Errorf("checkShippable(file:// manifest) = %v, want local files error", err)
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

	// Start fake modelstore + real vxpu-agent + vxpu-router, letting the agent
	// supervise both the Python compiler and executor processes.
	ts := weightstoretest.NewServer(t)
	agentStore := weightstore.New(ts.URL)

	procs := agent.DefaultProcesses()
	execCfg := procs["executor"]
	execCfg.Binary = pythonBin
	execCfg.Args = []string{"-m", "vxpu.server", "--device", device}
	execCfg.Env = append(execCfg.Env,
		"PYTHONPATH="+pythonDir,
		"VXPU_WORK_DIR="+workDir,
		"VXPU_RUN_RECORD="+runRecordPath,
	)
	procs["executor"] = execCfg

	compCfg := procs["compiler"]
	compCfg.Binary = pythonBin
	compCfg.Env = append(compCfg.Env, "PYTHONPATH="+pythonDir)
	if venvBin := filepath.Dir(pythonBin); venvBin != "" {
		compCfg.Env = append(compCfg.Env, "PATH="+venvBin+":"+os.Getenv("PATH"))
	}
	procs["compiler"] = compCfg

	agentAddr, stopAgent := startRealAgentServer(t, "", pythonBin, agentStore, procs, "test-commit")
	t.Cleanup(stopAgent)

	agentConn, err := grpc.NewClient(agentAddr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("dial agent: %v", err)
	}
	t.Cleanup(func() { _ = agentConn.Close() })
	agentClient := pb.NewAgentClient(agentConn)

	routerSrv := router.NewServer(nil, "", "", "")
	routerSrv.UseLocalAgent(agentAddr)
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
	routerAddr := routerLis.Addr().String()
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
    quant_method="gptq",
    sym=True,
    scales_dtype=__import__("torch").float16,
)
export_artifact(draft_model, draft_art, max_cache_len=64)
`, td, draftArtDir, strings.Join(tokStrings, ","))

	// Step 4: Emit separate-draft --goal=speed plan via `vxpu plan emit`, build
	// both target verify.pt2 and draft decode.pt2 packages, load via vxpu-router,
	// and verify compiled/captured execution and exact greedy tokens.
	specPlanPath := filepath.Join(td, "spec.pb")
	if err := cmdPlanEmit(ctx, []string{
		"--artifact", targetArtDir,
		"--draft-artifact", draftArtDir,
		"--goal", "speed",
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
	verifyProg := kernelplan.PrimaryProgram(specPlan)
	draftProg := kernelplan.ProgramByName(specPlan, specPlan.GetSpeculation().GetDraftProgram())
	if specPlan.GetSpeculation().GetDepth() != 3 || draftProg == nil || draftProg.GetArtifact() != draftArtDir {
		t.Fatalf("spec plan = %+v (draftProg=%+v), want depth=3 draft=%q", specPlan.GetSpeculation(), draftProg, draftArtDir)
	}
	wantRun := planpb.SegmentRun_SEGMENT_RUN_PACKAGE
	if device == "cuda" {
		wantRun = planpb.SegmentRun_SEGMENT_RUN_CAPTURED
	}
	if len(verifyProg.GetSegments()) == 0 {
		t.Fatalf("speculative --goal=speed plan emitted 0 verify segments")
	}
	for _, seg := range verifyProg.GetSegments() {
		if !seg.GetHost() && (seg.GetRun() != wantRun || seg.GetPackageKey() == "") {
			t.Fatalf("verify segment %q = (run=%v, key=%q), want (run=%v, non-empty key)",
				seg.GetName(), seg.GetRun(), seg.GetPackageKey(), wantRun)
		}
	}
	if device == "cuda" {
		var sawTriton bool
		for _, site := range verifyProg.GetSites() {
			if site.GetBody() == "gpu_triton" {
				sawTriton = true
				break
			}
		}
		if !sawTriton {
			t.Fatalf("speculative CUDA --goal=speed plan selected no gpu_triton sites: %+v", verifyProg.GetSites())
		}
		for _, wantPrefix := range []string{
			"int4_linear",
			"int4_moe_swiglu",
			"paged_kv_write",
			"paged_gqa_attention",
			"fused_qk_norm_rope",
			"fused_add_rmsnorm",
		} {
			var matched bool
			for _, site := range draftProg.GetSites() {
				if strings.HasPrefix(site.GetId(), wantPrefix) && site.GetBody() == "gpu_triton" {
					matched = true
					break
				}
			}
			if !matched {
				t.Fatalf("4-bit dense qwen3 draft CUDA plan missing gpu_triton site for %s: %+v", wantPrefix, draftProg.GetSites())
			}
		}
	}
	if len(draftProg.GetSegments()) == 0 {
		t.Fatalf("speculative --goal=speed plan emitted empty draft program: %+v", draftProg)
	}
	for _, seg := range draftProg.GetSegments() {
		if !seg.GetHost() && (seg.GetRun() != wantRun || seg.GetPackageKey() == "") {
			t.Fatalf("draft segment %q = (run=%v, key=%q), want (run=%v, non-empty key)",
				seg.GetName(), seg.GetRun(), seg.GetPackageKey(), wantRun)
		}
	}

	readModelName := func(raw []byte) string {
		var m struct {
			Source struct {
				Repo string `json:"repo"`
			} `json:"source"`
			Model string `json:"model"`
		}
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatalf("unmarshal manifest: %v", err)
		}
		if m.Source.Repo != "" {
			return m.Source.Repo
		}
		return m.Model
	}
	targetModel := readModelName(manifestBytes)
	draftModel := draftProg.GetModel()
	targetArtRef := ts.PutArtifact(t, weightstore.ArtifactRepository(targetModel), "spec-tag", targetArtDir)
	draftArtRef := ts.PutArtifact(t, weightstore.ArtifactRepository(draftModel), "spec-tag", draftArtDir)
	if err := cmdPlanPackages(ctx, []string{
		"--plan", specPlanPath,
		"--artifact", targetArtRef,
		"--model", targetModel,
		"--artifact", kernelplan.ProgramNameDraft + "=" + draftArtRef,
		"--machine-kind", machineKind,
		"--modelstore", ts.URL,
		"--build",
		"--agent", agentAddr,
	}); err != nil {
		t.Fatalf("cmdPlanPackages(spec --build): %v", err)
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
	if len(kernelplan.PrimaryProgram(specRec).GetSegments()) == 0 {
		t.Fatalf("speculative run record has 0 measured segments, expected compiled verify segments")
	}
	if procResp, err := agentClient.GetProcess(ctx, &pb.GetProcessRequest{Id: "executor"}); err == nil {
		execLog := procResp.GetStatus().GetOutput()
		if !strings.Contains(execLog, "verify graph follows plan:") {
			t.Errorf("executor log missing 'verify graph follows plan:'\nlog:\n%s", execLog)
		}
		if !strings.Contains(execLog, "decode graph follows plan:") {
			t.Errorf("executor log missing draft 'decode graph follows plan:'\nlog:\n%s", execLog)
		}
		if !strings.Contains(execLog, "(plan_file)") {
			t.Errorf("executor log missing active plan_table from plan_file\nlog:\n%s", execLog)
		}
		if endpoint := procResp.GetStatus().GetEndpoint(); endpoint != "" {
			execConn, err := grpc.NewClient(endpoint, grpc.WithTransportCredentials(insecure.NewCredentials()))
			if err != nil {
				t.Fatalf("dial executor %s: %v", endpoint, err)
			}
			t.Cleanup(func() { _ = execConn.Close() })
			execClient := pb.NewExecutorClient(execConn)
			telSess, err := execClient.NewSession(ctx, &pb.NewSessionRequest{})
			if err != nil {
				t.Fatalf("executor NewSession(telemetry): %v", err)
			}
			telStream, err := execClient.Execute(ctx, &pb.ExecuteRequest{
				Request: &pb.GenerateRequest{
					SessionId:    telSess.GetSessionId(),
					InputIds:     prompt,
					MaxNewTokens: proto.Int32(maxNew),
					DoSample:     proto.Bool(false),
					IgnoreEos:    proto.Bool(true),
				},
				Telemetry: pb.Telemetry_TELEMETRY_SUMMARY,
			})
			if err != nil {
				t.Fatalf("executor Execute(telemetry): %v", err)
			}
			var telJSON string
			for {
				chunk, err := telStream.Recv()
				if err == io.EOF {
					break
				}
				if err != nil {
					t.Fatalf("executor Execute(telemetry).Recv: %v", err)
				}
				if chunk.GetTelemetryJson() != "" {
					telJSON = chunk.GetTelemetryJson()
				}
			}
			if !strings.Contains(telJSON, `"segments"`) || !strings.Contains(telJSON, `"by_kind_ms_per_step"`) {
				t.Fatalf("speculative TELEMETRY_SUMMARY missing verify segment timing: %s", telJSON)
			}
		}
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

	// Step 5: Closed-loop `vxpu plan emit --run-record --goal speed` chooses depth from
	// the measured run record, reuses the compiled verify + draft packages, and
	// verifies identical greedy tokens through vxpu-router.
	chosenPlanPath := filepath.Join(td, "chosen.pb")
	if err := cmdPlanEmit(ctx, []string{
		"--artifact", targetArtDir,
		"--draft-artifact", draftArtDir,
		"--run-record", runRecordPath,
		"--goal", "speed",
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
		calRec := proto.CloneOf(specRec)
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
			"--goal", "speed",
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
