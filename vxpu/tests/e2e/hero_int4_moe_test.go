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

package e2e

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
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
	"k8s.io/klog/v2"

	"github.com/gke-labs/generation-ai/vxpu/pkg/agent"
	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

const (
	heroInt4MachineKind = "gpu:nvidia l4"
	heroInt4L4GBps      = 300.0
	heroInt4ModelName   = "hero/qwen3-moe-int4"
	heroInt4TreeCommit  = "hero-int4-moe-test"
)

// TestHeroQwen3MoEInt4 drives the 4-step Qwen3-MoE INT4 Hero Journey from Go
// through the real planner -> PlanFile -> CompilerClient -> Executor gRPC stack:
//  1. Export a packed INT4 Qwen3-MoE artifact and upload it to a local modelstore.
//  2. Emit a locked-off unoptimized plan (compilation, CUDA graph, and kernel
//     replacements disabled) and run greedy decode through the real executor.
//  3. Emit an optimized --goal=speed plan (fused vxpu::int4_linear / vxpu::int4_moe
//     with CUDA graph capture), compile packages through the real compiler server,
//     stage them through vxpu-agent, and run greedy decode through the executor.
//  4. Compare tokens and latency and validate the EXPLAIN ANALYZE plan tree.
func TestHeroQwen3MoEInt4(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Minute)
	defer cancel()
	log := klog.FromContext(ctx)

	vxpuRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("resolve vxpu root: %v", err)
	}
	repoRoot := filepath.Dir(vxpuRoot)
	pyBin := findHeroPythonBin(repoRoot)
	pyDir := filepath.Join(vxpuRoot, "python")

	if !hasCUDAAndTriton(ctx, pyBin, pyDir) {
		if os.Getenv("VXPU_REQUIRE_GPU") == "1" {
			t.Fatalf("CUDA and Triton are required when VXPU_REQUIRE_GPU=1 (python=%s)", pyBin)
		}
		t.Skip("CUDA GPU with Triton unavailable; set VXPU_REQUIRE_GPU=1 on an L4 GPU")
	}

	tmpDir := t.TempDir()
	modelDir := os.Getenv("VXPU_HERO_INT4_MODEL")
	if modelDir == "" {
		modelDir = filepath.Join(tmpDir, "model")
		genScript := "import sys, torch; from vxpu.fixtures import tiny_qwen3_moe; tiny_qwen3_moe.write(sys.argv[1], dtype=torch.bfloat16, quant_method='gptq', checkpoint_format='gptq_v2', seed=1)"
		if err := runPythonStep(ctx, pyBin, pyDir, nil, "-c", genScript, modelDir); err != nil {
			t.Fatalf("Step 1 (generate synthetic Qwen3-MoE INT4 fixture): %v", err)
		}
	}

	// Step 1: Export weightless artifact and upload to local OCI modelstore.
	artifactDir := filepath.Join(tmpDir, "artifact")
	if err := runPythonStep(ctx, pyBin, pyDir, nil, "-m", "vxpu.export", modelDir, "--out", artifactDir, "--max-cache-len", "128"); err != nil {
		t.Fatalf("Step 1 (export Qwen3-MoE INT4 artifact): %v", err)
	}

	manifestBytes, err := os.ReadFile(filepath.Join(artifactDir, "manifest.json"))
	if err != nil {
		t.Fatalf("read manifest.json: %v", err)
	}
	bindingBytes, err := os.ReadFile(filepath.Join(artifactDir, "binding.json"))
	if err != nil {
		t.Fatalf("read binding.json: %v", err)
	}
	prefillBytes, err := os.ReadFile(filepath.Join(artifactDir, "prefill.pt2"))
	if err != nil {
		t.Fatalf("read prefill.pt2: %v", err)
	}
	decodeBytes, err := os.ReadFile(filepath.Join(artifactDir, "decode.pt2"))
	if err != nil {
		t.Fatalf("read decode.pt2: %v", err)
	}

	segs, err := kernelplan.ReadSegmentsFromBytes(decodeBytes, manifestBytes, bindingBytes)
	if err != nil {
		t.Fatalf("ReadSegmentsFromBytes: %v", err)
	}
	var int4LinearSites, int4MoESites int
	for _, seg := range segs {
		for _, cs := range seg.GetCallSites() {
			switch cs.GetOp() {
			case "vxpu::int4_linear":
				int4LinearSites++
			case "vxpu::int4_moe":
				int4MoESites++
			}
		}
	}
	if int4LinearSites == 0 || int4MoESites == 0 {
		t.Fatalf("Step 1 expected vxpu::int4_linear and vxpu::int4_moe sites in decode.pt2, got int4_linear=%d int4_moe=%d", int4LinearSites, int4MoESites)
	}

	storeSrv := newHeroModelstoreServer(t)
	defer storeSrv.Close()
	storeClient := weightstore.New(storeSrv.URL)
	artifactRepo := weightstore.ArtifactRepository(heroInt4ModelName)
	artifactTag := "hero-int4"
	uploadHeroArtifact(t, storeSrv.URL, artifactRepo, artifactTag, artifactDir)
	artifactRef := artifactRepo + ":" + artifactTag

	log.Info("Hero Step 1 complete", "segments", len(segs), "int4_linear_sites", int4LinearSites, "int4_moe_sites", int4MoESites)

	// Step 2: Emit locked-off unoptimized plan and execute through the real executor.
	unoptPlan, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
		ManifestBytes: manifestBytes,
		BindingBytes:  bindingBytes,
		DecodeGraph:   decodeBytes,
		TreeCommit:    heroInt4TreeCommit,
		MachineKind:   heroInt4MachineKind,
		Goal:          planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH,
		Optimizer: &planpb.OptimizerOptions{
			DisableCompilation:        true,
			DisableCudaGraph:          true,
			DisableKernelReplacements: true,
		},
	})
	if err != nil {
		t.Fatalf("Step 2 PlanArtifact (unoptimized): %v", err)
	}
	verifyUnoptimizedPlan(t, unoptPlan)

	unoptRecPath := filepath.Join(tmpDir, "unopt_record.pb")
	unoptRun, err := runHeroExecutor(ctx, t, pyBin, pyDir, filepath.Join(tmpDir, "exec-unopt"), "", unoptRecPath,
		manifestBytes, bindingBytes, prefillBytes, decodeBytes, unoptPlan, []int32{11, 22, 33, 44, 55}, 2, 16)
	if err != nil {
		t.Fatalf("Step 2 execute unoptimized plan: %v", err)
	}
	log.Info("Hero Step 2 complete", "plan_hash", unoptPlan.GetPlanHash(), "ms_per_tok", unoptRun.msPerTok, "tokens", unoptRun.tokens)

	// Step 3: Emit --goal=speed plan, compile packages via CompilerClient, stage via agent, execute.
	optPlan, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
		ManifestBytes: manifestBytes,
		BindingBytes:  bindingBytes,
		DecodeGraph:   decodeBytes,
		TreeCommit:    heroInt4TreeCommit,
		MachineKind:   heroInt4MachineKind,
		Goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
	})
	if err != nil {
		t.Fatalf("Step 3 PlanArtifact (speed): %v", err)
	}
	verifyOptimizedPlan(t, optPlan, unoptPlan.GetPlanHash())

	pkgs, err := kernelplan.RequiredPackages(optPlan, optPlan.GetSegments(), heroInt4MachineKind)
	if err != nil {
		t.Fatalf("Step 3 RequiredPackages: %v", err)
	}
	if len(pkgs) == 0 {
		t.Fatal("Step 3 expected at least one required compiled package for speed plan")
	}

	agentWorkDir := filepath.Join(tmpDir, "agent-work")
	if err := os.MkdirAll(agentWorkDir, 0755); err != nil {
		t.Fatalf("mkdir agent work dir: %v", err)
	}
	pkgCacheDir := compileAndStagePackages(ctx, t, pyBin, pyDir, agentWorkDir, storeClient, artifactRef, optPlan, pkgs)

	optRecPath := filepath.Join(tmpDir, "opt_record.pb")
	optRun, err := runHeroExecutor(ctx, t, pyBin, pyDir, filepath.Join(tmpDir, "exec-opt"), pkgCacheDir, optRecPath,
		manifestBytes, bindingBytes, prefillBytes, decodeBytes, optPlan, []int32{11, 22, 33, 44, 55}, 2, 16)
	if err != nil {
		t.Fatalf("Step 3 execute optimized plan: %v", err)
	}
	log.Info("Hero Step 3 complete", "plan_hash", optPlan.GetPlanHash(), "ms_per_tok", optRun.msPerTok, "tokens", optRun.tokens)

	// Step 4: Compare outputs, verify speedup, and validate EXPLAIN ANALYZE tree.
	if !slices.Equal(unoptRun.tokens, optRun.tokens) {
		t.Fatalf("Step 4 token mismatch: unoptimized=%v optimized=%v", unoptRun.tokens, optRun.tokens)
	}
	if optRun.msPerTok <= 0 || unoptRun.msPerTok <= 0 {
		t.Fatalf("Step 4 invalid latency measurements: unopt=%.4f ms/tok opt=%.4f ms/tok", unoptRun.msPerTok, optRun.msPerTok)
	}
	speedup := unoptRun.msPerTok / optRun.msPerTok
	if speedup <= 1.0 {
		t.Fatalf("Step 4 expected optimized plan speedup > 1.0x, got %.2fx (unopt=%.3f ms/tok, opt=%.3f ms/tok)", speedup, unoptRun.msPerTok, optRun.msPerTok)
	}

	optRec, err := kernelplan.ReadPlan(optRecPath)
	if err != nil {
		t.Fatalf("Step 4 ReadPlan opt record: %v", err)
	}
	tree := kernelplan.BuildModelTree(heroInt4ModelName, segs)
	if err := kernelplan.AttachPlan(tree, artifactDir, optPlan, optRec); err != nil {
		t.Fatalf("Step 4 AttachPlan: %v", err)
	}
	if !tree.GetHasPlan() || !tree.GetHasMeasurements() {
		t.Fatalf("Step 4 EXPLAIN ANALYZE tree missing plan/measurements: has_plan=%v has_measurements=%v", tree.GetHasPlan(), tree.GetHasMeasurements())
	}
	if tree.GetPlannedCallSites() == 0 || tree.GetPlannedCallSites() != tree.GetTotalCallSites() {
		t.Fatalf("Step 4 EXPLAIN ANALYZE planned_call_sites=%d total_call_sites=%d, want equal and > 0", tree.GetPlannedCallSites(), tree.GetTotalCallSites())
	}
	if tree.GetDifferingCallSites() != 0 {
		t.Fatalf("Step 4 EXPLAIN ANALYZE differing_call_sites=%d, want 0", tree.GetDifferingCallSites())
	}
	for _, s := range tree.GetUnmatchedPlanSites() {
		if s.GetBody() != "" {
			t.Fatalf("Step 4 EXPLAIN ANALYZE unmatched body-bearing plan site: %v", s)
		}
	}

	activeBytes := computeActiveDecodeBytes(manifestBytes, bindingBytes)
	floorMs := (float64(activeBytes) / (heroInt4L4GBps * 1e9)) * 1000.0
	t.Logf("Qwen3-MoE INT4 Hero Journey (Go-driven on %s): unoptimized=%.3f ms/tok -> optimized=%.3f ms/tok (%.2fx speedup), tokens_match=true (%d tokens), active_bytes=%.2f MB, L4_floor=%.4f ms/tok, planned_sites=%d, differing_sites=%d",
		heroInt4MachineKind, unoptRun.msPerTok, optRun.msPerTok, speedup, len(optRun.tokens),
		float64(activeBytes)/1e6, floorMs, tree.GetPlannedCallSites(), tree.GetDifferingCallSites())
}

func verifyUnoptimizedPlan(t *testing.T, plan *planpb.PlanFile) {
	t.Helper()
	opt := plan.GetOptimizerOptions()
	if opt == nil || !opt.GetDisableCompilation() || !opt.GetDisableCudaGraph() || !opt.GetDisableKernelReplacements() {
		t.Fatalf("expected all optimizer locks enabled on unoptimized plan, got %+v", opt)
	}
	for _, seg := range plan.GetSegments() {
		if seg.GetRun() != planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH {
			t.Errorf("unoptimized segment %s run = %v, want SEGMENT_RUN_PLAIN_TORCH", seg.GetName(), seg.GetRun())
		}
		if seg.GetPackageKey() != "" {
			t.Errorf("unoptimized segment %s package_key = %q, want empty", seg.GetName(), seg.GetPackageKey())
		}
	}
	for _, site := range plan.GetSites() {
		if site.GetBody() != "" && site.GetBody() != "reference" {
			t.Errorf("unoptimized site %s body = %q, want reference", site.GetId(), site.GetBody())
		}
	}
}

func verifyOptimizedPlan(t *testing.T, optPlan *planpb.PlanFile, unoptHash string) {
	t.Helper()
	if optPlan.GetGoal() != planpb.PlanGoal_PLAN_GOAL_SPEED {
		t.Fatalf("optimized plan goal = %v, want PLAN_GOAL_SPEED", optPlan.GetGoal())
	}
	if optPlan.GetOptimizerOptions() != nil {
		t.Fatalf("optimized plan OptimizerOptions = %+v, want nil", optPlan.GetOptimizerOptions())
	}
	if optPlan.GetPlanHash() == unoptHash {
		t.Fatalf("optimized and unoptimized plans share identical plan_hash %s", unoptHash)
	}
	var capturedSegs int
	for _, seg := range optPlan.GetSegments() {
		if seg.GetHost() {
			continue
		}
		if seg.GetRun() != planpb.SegmentRun_SEGMENT_RUN_CAPTURED {
			t.Errorf("optimized segment %s run = %v, want SEGMENT_RUN_CAPTURED", seg.GetName(), seg.GetRun())
		}
		if seg.GetPackageKey() == "" {
			t.Errorf("optimized segment %s missing package_key", seg.GetName())
		}
		capturedSegs++
	}
	if capturedSegs == 0 {
		t.Fatal("optimized plan has no SEGMENT_RUN_CAPTURED segments")
	}
	var tritonSites int
	for _, site := range optPlan.GetSites() {
		if site.GetBody() == "gpu_triton" {
			tritonSites++
		}
	}
	if tritonSites == 0 {
		t.Fatal("optimized plan has no gpu_triton call sites")
	}
}

type heroRunResult struct {
	tokens   []int32
	msPerTok float64
}

func runHeroExecutor(
	ctx context.Context,
	t *testing.T,
	pyBin, pyDir, workDir, pkgCacheDir, recordPath string,
	manifestBytes, bindingBytes, prefillBytes, decodeBytes []byte,
	plan *planpb.PlanFile,
	promptIDs []int32,
	warmupTokens, maxNewTokens int32,
) (*heroRunResult, error) {
	t.Helper()
	if err := os.MkdirAll(workDir, 0755); err != nil {
		return nil, err
	}
	port, err := pickFreePort()
	if err != nil {
		return nil, err
	}
	cmd := exec.CommandContext(ctx, pyBin, "-m", "vxpu.server",
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--device", "cuda",
	)
	env := append(os.Environ(),
		"PYTHONPATH="+pyDir,
		"VXPU_RUN_RECORD="+recordPath,
	)
	if pkgCacheDir != "" {
		env = append(env, "VXPU_AOTI_CACHE_DIR="+pkgCacheDir)
	}
	cmd.Env = env
	var stderr bytes.Buffer
	cmd.Stdout = &stderr
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start vxpu.server: %w", err)
	}
	defer func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	}()

	addr := fmt.Sprintf("127.0.0.1:%d", port)
	if err := waitTCPReady(ctx, addr, 30*time.Second); err != nil {
		return nil, fmt.Errorf("executor did not start (%w):\n%s", err, stderr.String())
	}

	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return nil, fmt.Errorf("dial executor: %w", err)
	}
	defer func() { _ = conn.Close() }()
	client := pb.NewExecutorClient(conn)

	loadResp, err := client.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: string(manifestBytes),
		BindingJson:  string(bindingBytes),
		PrefillGraph: prefillBytes,
		DecodeGraph:  decodeBytes,
		PlanFile:     plan,
	})
	if err != nil {
		return nil, fmt.Errorf("LoadModel RPC: %w\nexecutor logs:\n%s", err, stderr.String())
	}
	if !loadResp.GetSuccess() {
		return nil, fmt.Errorf("LoadModel returned success=false\nexecutor logs:\n%s", stderr.String())
	}

	for {
		gl, err := client.GetLoad(ctx, &pb.GetLoadRequest{})
		if err != nil {
			return nil, fmt.Errorf("GetLoad RPC: %w", err)
		}
		switch gl.GetState() {
		case pb.LoadState_LOAD_STATE_READY:
			if gl.GetPlanHash() != plan.GetPlanHash() {
				return nil, fmt.Errorf("GetLoad plan_hash = %q, want %q", gl.GetPlanHash(), plan.GetPlanHash())
			}
			goto loaded
		case pb.LoadState_LOAD_STATE_FAILED:
			return nil, fmt.Errorf("executor load failed: %s\nexecutor logs:\n%s", gl.GetError(), stderr.String())
		}
		select {
		case <-ctx.Done():
			return nil, fmt.Errorf("waiting for GetLoad READY: %w", ctx.Err())
		case <-time.After(100 * time.Millisecond):
		}
	}

loaded:
	// Warmup pass so CUDA graphs and Triton kernels are warm before measurement.
	if _, _, err := runGreedyGenerate(ctx, client, promptIDs, warmupTokens); err != nil {
		return nil, fmt.Errorf("warmup execute: %w\nexecutor logs:\n%s", err, stderr.String())
	}
	// Timed pass writes the run record for this plan.
	tokens, rpcMsPerTok, err := runGreedyGenerate(ctx, client, promptIDs, maxNewTokens)
	if err != nil {
		return nil, fmt.Errorf("timed execute: %w\nexecutor logs:\n%s", err, stderr.String())
	}
	msPerTok := rpcMsPerTok
	if rec, err := kernelplan.ReadPlan(recordPath); err == nil && rec.GetStats().GetMedianStepMs() > 0 {
		msPerTok = rec.GetStats().GetMedianStepMs()
	}
	return &heroRunResult{tokens: tokens, msPerTok: msPerTok}, nil
}

func runGreedyGenerate(ctx context.Context, client pb.ExecutorClient, promptIDs []int32, maxNewTokens int32) ([]int32, float64, error) {
	sess, err := client.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		return nil, 0, fmt.Errorf("NewSession: %w", err)
	}
	doSample := false
	temp := float32(0)
	ignoreEOS := true
	stream, err := client.Execute(ctx, &pb.ExecuteRequest{
		Request: &pb.GenerateRequest{
			SessionId:    sess.GetSessionId(),
			InputIds:     promptIDs,
			MaxNewTokens: &maxNewTokens,
			DoSample:     &doSample,
			Temperature:  &temp,
			IgnoreEos:    &ignoreEOS,
		},
	})
	if err != nil {
		return nil, 0, fmt.Errorf("Execute: %w", err)
	}
	var tokens []int32
	var msPerTok float64
	for {
		msg, err := stream.Recv()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, 0, fmt.Errorf("Execute recv: %w", err)
		}
		resp := msg.GetResponse()
		tokens = append(tokens, resp.GetTokenIds()...)
		if resp.GetDone() {
			msPerTok = float64(resp.GetMsPerToken())
		}
	}
	return tokens, msPerTok, nil
}

func compileAndStagePackages(
	ctx context.Context,
	t *testing.T,
	pyBin, pyDir, agentWorkDir string,
	storeClient *weightstore.Client,
	artifactRef string,
	plan *planpb.PlanFile,
	pkgs []*planpb.Package,
) string {
	t.Helper()
	procs := agent.DefaultProcesses()
	cfg := procs["compiler"]
	cfg.Binary = pyBin
	cfg.Env = append(cfg.Env, "PYTHONPATH="+pyDir)
	if venvBin := filepath.Dir(pyBin); venvBin != "" {
		cfg.Env = append(cfg.Env, "PATH="+venvBin+":"+os.Getenv("PATH"))
	}
	procs["compiler"] = cfg

	agentSrv := agent.NewServer("", agentWorkDir, storeClient)
	agentSrv.Host = "127.0.0.1"
	agentSrv.SoftwareVersion = heroInt4TreeCommit
	agentSrv.Processes = procs

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen agent: %v", err)
	}
	grpcSrv := grpc.NewServer()
	pb.RegisterAgentServer(grpcSrv, agentSrv)
	go func() { _ = grpcSrv.Serve(lis) }()
	defer func() {
		agentSrv.Stop()
		grpcSrv.Stop()
		_ = lis.Close()
	}()

	agentConn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("dial agent: %v", err)
	}
	defer func() { _ = agentConn.Close() }()

	keys := make([]string, 0, len(pkgs))
	for _, p := range pkgs {
		keys = append(keys, p.GetKey())
	}

	cc := kernelplan.NewCompilerClient(pb.NewAgentClient(agentConn), storeClient)
	rep, err := cc.Compile(ctx, heroInt4ModelName, &pb.CompileRequest{
		Artifact:        artifactRef,
		Plan:            plan,
		MachineKind:     heroInt4MachineKind,
		SoftwareVersion: heroInt4TreeCommit,
		Device:          "cuda",
		Packages:        pkgs,
		Model:           heroInt4ModelName,
	})
	if err != nil {
		t.Fatalf("CompilerClient.Compile: %v", err)
	}
	if len(rep.Failed) > 0 || len(rep.Missing) > 0 {
		t.Fatalf("CompilerClient.Compile incomplete: present=%d failed=%v missing=%v", len(rep.Present), rep.Failed, rep.Missing)
	}

	if _, err := pb.NewAgentClient(agentConn).StagePackages(ctx, &pb.StagePackagesRequest{
		Model: heroInt4ModelName,
		Keys:  keys,
	}); err != nil {
		t.Fatalf("Agent.StagePackages: %v", err)
	}
	return filepath.Join(agentWorkDir, "packages")
}

func newHeroModelstoreServer(t *testing.T) *httptest.Server {
	t.Helper()
	var mu sync.Mutex
	blobs := map[string][]byte{}
	manifests := map[string][]byte{}
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		if sha, ok := strings.CutPrefix(r.URL.Path, "/blobs/"); ok {
			if data, ok := blobs["sha256:"+sha]; ok {
				if r.Method != http.MethodHead {
					_, _ = w.Write(data)
				}
				return
			}
			http.NotFound(w, r)
			return
		}
		if strings.Contains(r.URL.Path, "/resolve/") {
			trimmed := strings.TrimPrefix(r.URL.Path, "/")
			repo, rest, ok := strings.Cut(trimmed, "/resolve/")
			if !ok {
				http.NotFound(w, r)
				return
			}
			tag, filePath, ok := strings.Cut(rest, "/")
			if !ok {
				http.NotFound(w, r)
				return
			}
			mBytes, ok := manifests[repo+":"+tag]
			if !ok {
				http.NotFound(w, r)
				return
			}
			var m weightstore.Manifest
			if err := json.Unmarshal(mBytes, &m); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			for _, layer := range m.Layers {
				if layer.Annotations["org.opencontainers.image.title"] == filePath {
					if data, ok := blobs[layer.Digest]; ok {
						_, _ = w.Write(data)
						return
					}
				}
			}
			http.NotFound(w, r)
			return
		}
		path := strings.TrimPrefix(r.URL.Path, "/v2/")
		switch {
		case r.Method == http.MethodPost && strings.Contains(path, "/blobs/uploads/"):
			digest := r.URL.Query().Get("digest")
			data, _ := io.ReadAll(r.Body)
			blobs[digest] = data
			w.WriteHeader(http.StatusCreated)
		case (r.Method == http.MethodGet || r.Method == http.MethodHead) && strings.Contains(path, "/blobs/"):
			digest := path[strings.LastIndex(path, "/")+1:]
			if data, ok := blobs[digest]; ok {
				if r.Method != http.MethodHead {
					_, _ = w.Write(data)
				}
			} else {
				http.NotFound(w, r)
			}
		case strings.Contains(path, "/manifests/"):
			i := strings.Index(path, "/manifests/")
			key := path[:i] + ":" + path[i+len("/manifests/"):]
			if r.Method == http.MethodPut {
				data, _ := io.ReadAll(r.Body)
				manifests[key] = data
				w.WriteHeader(http.StatusCreated)
			} else if data, ok := manifests[key]; ok {
				if r.Method != http.MethodHead {
					_, _ = w.Write(data)
				}
			} else {
				http.NotFound(w, r)
			}
		default:
			http.NotFound(w, r)
		}
	}))
}

func uploadHeroArtifact(t *testing.T, storeURL, repo, tag, artDir string) {
	t.Helper()
	var layers []weightstore.Layer
	for _, name := range []string{"manifest.json", "binding.json", "prefill.pt2", "decode.pt2"} {
		data, err := os.ReadFile(filepath.Join(artDir, name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, fmt.Sprintf("%s/v2/%s/blobs/uploads/?digest=%s", storeURL, repo, digest), bytes.NewReader(data))
		if err != nil {
			t.Fatalf("upload req %s: %v", name, err)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil || resp.StatusCode != http.StatusCreated {
			t.Fatalf("upload blob %s: err=%v status=%v", name, err, resp)
		}
		_ = resp.Body.Close()
		layers = append(layers, weightstore.Layer{
			MediaType:   "application/octet-stream",
			Digest:      digest,
			Size:        int64(len(data)),
			Annotations: map[string]string{"org.opencontainers.image.title": name},
		})
	}
	body, err := json.Marshal(weightstore.Manifest{
		SchemaVersion: 2,
		MediaType:     "application/vnd.oci.image.manifest.v1+json",
		Layers:        layers,
	})
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPut, fmt.Sprintf("%s/v2/%s/manifests/%s", storeURL, repo, tag), bytes.NewReader(body))
	if err != nil {
		t.Fatalf("manifest req: %v", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusCreated {
		t.Fatalf("put manifest: err=%v status=%v", err, resp)
	}
	_ = resp.Body.Close()
}

func computeActiveDecodeBytes(manifestBytes, bindingBytes []byte) int64 {
	var manifest struct {
		Config struct {
			NumExperts       int `json:"num_experts"`
			NumLocalExperts  int `json:"num_local_experts"`
			NumExpertsPerTok int `json:"num_experts_per_tok"`
		} `json:"config"`
		Tensors map[string]struct {
			Shape []int64 `json:"shape"`
			Dtype string  `json:"dtype"`
		} `json:"tensors"`
	}
	if err := json.Unmarshal(manifestBytes, &manifest); err != nil {
		return 0
	}
	var binding struct {
		Bound map[string]struct {
			Shape []int64 `json:"shape"`
			Dtype string  `json:"dtype"`
		} `json:"bound"`
		Stacked map[string]struct {
			Parts [][]string `json:"parts"`
		} `json:"stacked"`
	}
	if err := json.Unmarshal(bindingBytes, &binding); err != nil {
		return 0
	}
	elemBytes := func(dtype string) int64 {
		switch strings.ToUpper(dtype) {
		case "I32", "F32", "INT32", "FLOAT32":
			return 4
		case "BF16", "F16", "BFLOAT16", "FLOAT16":
			return 2
		case "F8_E4M3", "I8", "U8", "INT8", "UINT8":
			return 1
		default:
			return 2
		}
	}
	shapeBytes := func(shape []int64, dtype string) int64 {
		n := elemBytes(dtype)
		for _, d := range shape {
			n *= d
		}
		return n
	}

	var total int64
	for fqn, ref := range binding.Bound {
		if strings.HasSuffix(fqn, "embed_tokens.weight") && len(ref.Shape) > 1 {
			total += shapeBytes(ref.Shape[1:], ref.Dtype)
			continue
		}
		total += shapeBytes(ref.Shape, ref.Dtype)
	}
	numExperts := manifest.Config.NumExperts
	if numExperts <= 0 {
		numExperts = manifest.Config.NumLocalExperts
	}
	topK := manifest.Config.NumExpertsPerTok
	if numExperts <= 0 || topK <= 0 {
		numExperts = 1
		topK = 1
	}
	for _, bank := range binding.Stacked {
		if len(bank.Parts) == 0 {
			continue
		}
		var perExpert int64
		for _, tName := range bank.Parts[0] {
			if t, ok := manifest.Tensors[tName]; ok {
				perExpert += shapeBytes(t.Shape, t.Dtype)
			}
		}
		active := len(bank.Parts)
		if active == numExperts && topK < active {
			active = topK
		}
		total += int64(active) * perExpert
	}
	return total
}

func findHeroPythonBin(repoRoot string) string {
	if py := os.Getenv("VXPU_PYTHON"); py != "" {
		return py
	}
	if venv := os.Getenv("VIRTUAL_ENV"); venv != "" {
		py := filepath.Join(venv, "bin", "python")
		if _, err := os.Stat(py); err == nil {
			return py
		}
	}
	venvPy := filepath.Join(repoRoot, ".venv", "bin", "python")
	if _, err := os.Stat(venvPy); err == nil {
		return venvPy
	}
	if py, err := exec.LookPath("python3"); err == nil {
		return py
	}
	return "python"
}

func hasCUDAAndTriton(ctx context.Context, pyBin, pyDir string) bool {
	cmd := exec.CommandContext(ctx, pyBin, "-c", "import torch, triton; assert torch.cuda.is_available()")
	cmd.Env = append(os.Environ(), "PYTHONPATH="+pyDir)
	return cmd.Run() == nil
}

func runPythonStep(ctx context.Context, pyBin, pyDir string, extraEnv []string, args ...string) error {
	cmd := exec.CommandContext(ctx, pyBin, args...)
	cmd.Env = append(append(os.Environ(), "PYTHONPATH="+pyDir), extraEnv...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s %s: %w\n%s", pyBin, strings.Join(args, " "), err, string(out))
	}
	return nil
}

func pickFreePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer func() { _ = l.Close() }()
	return l.Addr().(*net.TCPAddr).Port, nil
}

func waitTCPReady(ctx context.Context, addr string, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		conn, err := net.DialTimeout("tcp", addr, 200*time.Millisecond)
		if err == nil {
			_ = conn.Close()
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
	}
	return fmt.Errorf("timeout waiting for %s", addr)
}
