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

package planner

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

func findPythonExecutable() string {
	if py := os.Getenv("VXPU_PYTHON"); py != "" {
		return py
	}
	if venv := os.Getenv("VIRTUAL_ENV"); venv != "" {
		py := filepath.Join(venv, "bin", "python")
		if _, err := os.Stat(py); err == nil {
			return py
		}
	}
	for _, candidate := range []string{
		".venv/bin/python",
		"../.venv/bin/python",
		"../../.venv/bin/python",
		"../../../.venv/bin/python",
	} {
		if abs, err := filepath.Abs(candidate); err == nil {
			if _, err := os.Stat(abs); err == nil {
				return abs
			}
		}
	}
	return "python3"
}

func pythonHasCUDA(pythonExe string) bool {
	cmd := exec.Command(pythonExe, "-c", "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)")
	return cmd.Run() == nil
}

func reserveLoopbackPort(t *testing.T) int {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve loopback port: %v", err)
	}
	port := lis.Addr().(*net.TCPAddr).Port
	if err := lis.Close(); err != nil {
		t.Fatalf("close probe listener: %v", err)
	}
	return port
}

type exportedArtifactFiles struct {
	dir           string
	manifestBytes []byte
	bindingBytes  []byte
	prefillBytes  []byte
	decodeBytes   []byte
}

type executorRunResult struct {
	tokens         []int32
	peakGPUBytes   int64
	medianStepMs   float64
	bytesHydrated  int64
	observedBodies map[string][]string
}

func startExecutorServer(
	t *testing.T,
	ctx context.Context,
	pythonExe string,
	device string,
	aotiDir string,
	recordPath string,
) (string, *bytes.Buffer, func()) {
	t.Helper()
	port := reserveLoopbackPort(t)
	cmd := exec.CommandContext(
		ctx,
		pythonExe, "-m", "vxpu.server",
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--device", device,
	)
	var logs bytes.Buffer
	cmd.Stdout = &logs
	cmd.Stderr = &logs
	env := append(os.Environ(), "PYTHONUNBUFFERED=1", "VXPU_RUN_RECORD="+recordPath)
	if aotiDir != "" {
		env = append(env, "VXPU_AOTI_CACHE_DIR="+aotiDir)
	}
	cmd.Env = env
	if err := cmd.Start(); err != nil {
		t.Fatalf("start vxpu.server: %v", err)
	}
	stop := func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
		}
		_ = cmd.Wait()
	}
	return fmt.Sprintf("127.0.0.1:%d", port), &logs, stop
}

func waitForTestExecutorReady(t *testing.T, ctx context.Context, client pb.ExecutorClient, addr string, logs *bytes.Buffer) {
	t.Helper()
	deadline := time.Now().Add(30 * time.Second)
	for {
		callCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
		_, err := client.Describe(callCtx, &pb.DescribeRequest{})
		cancel()
		if err == nil {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("executor did not become ready at %s: %v; logs: %s", addr, err, logs.String())
		}
		time.Sleep(150 * time.Millisecond)
	}
}

func waitForModelLoaded(t *testing.T, ctx context.Context, client pb.ExecutorClient, logs *bytes.Buffer) int64 {
	t.Helper()
	deadline := time.Now().Add(3 * time.Minute)
	for {
		st, err := client.GetLoad(ctx, &pb.GetLoadRequest{})
		if err != nil {
			t.Fatalf("GetLoad failed: %v; logs: %s", err, logs.String())
		}
		if st.GetState() == pb.LoadState_LOAD_STATE_READY {
			return st.GetBytesRehydrated()
		}
		if st.GetState() == pb.LoadState_LOAD_STATE_FAILED {
			t.Fatalf("executor load failed: %s; logs: %s", st.GetError(), logs.String())
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for LOAD_STATE_READY (last state=%v); logs: %s", st.GetState(), logs.String())
		}
		time.Sleep(150 * time.Millisecond)
	}
}

func streamExecuteTokens(
	t *testing.T,
	ctx context.Context,
	client pb.ExecutorClient,
	sessionID string,
	prompt []int32,
	maxNewTokens int32,
	logs *bytes.Buffer,
) ([]int32, map[string][]string) {
	t.Helper()
	doSample := false
	ignoreEOS := true
	stream, err := client.Execute(ctx, &pb.ExecuteRequest{
		Request: &pb.GenerateRequest{
			SessionId:    sessionID,
			InputIds:     prompt,
			MaxNewTokens: &maxNewTokens,
			DoSample:     &doSample,
			IgnoreEos:    &ignoreEOS,
		},
		Telemetry: pb.Telemetry_TELEMETRY_SUMMARY,
	})
	if err != nil {
		t.Fatalf("Execute failed: %v; logs: %s", err, logs.String())
	}
	var tokens []int32
	observedSets := make(map[string]map[string]struct{})
	for {
		msg, err := stream.Recv()
		if err == io.EOF {
			return tokens, sortedObservedBodies(observedSets)
		}
		if err != nil {
			t.Fatalf("Execute stream recv failed: %v; logs: %s", err, logs.String())
		}
		resp := msg.GetResponse()
		if resp == nil {
			continue
		}
		if resp.GetDone() {
			if tel := msg.GetTelemetryJson(); tel != "" {
				if err := mergeTelemetryObservedBodies(tel, observedSets); err != nil {
					t.Fatalf("parse execute telemetry: %v", err)
				}
			}
			continue
		}
		tokens = append(tokens, resp.GetTokenIds()...)
	}
}

func readRunRecordStats(t *testing.T, recordPath string) (int64, float64) {
	t.Helper()
	if _, err := os.Stat(recordPath); err != nil {
		return 0, 0
	}
	rec, err := kernelplan.ReadPlan(recordPath)
	if err != nil {
		t.Fatalf("read run record %s: %v", recordPath, err)
	}
	stats := rec.GetStats()
	if stats == nil {
		return 0, 0
	}
	var peakGPU int64
	for _, peak := range stats.GetPerCardPeakMemory() {
		if peak > peakGPU {
			peakGPU = peak
		}
	}
	return peakGPU, stats.GetMedianStepMs()
}

func runPlanThroughExecutor(
	t *testing.T,
	ctx context.Context,
	pythonExe string,
	device string,
	aotiDir string,
	art exportedArtifactFiles,
	plan *planpb.PlanFile,
	prompt []int32,
	maxNewTokens int32,
) executorRunResult {
	t.Helper()
	recordPath := filepath.Join(t.TempDir(), "run_record.pb")
	addr, logs, stop := startExecutorServer(t, ctx, pythonExe, device, aotiDir, recordPath)
	defer stop()

	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("dial executor %s: %v", addr, err)
	}
	defer func() {
		_ = conn.Close()
	}()
	client := pb.NewExecutorClient(conn)
	waitForTestExecutorReady(t, ctx, client, addr, logs)

	switches, err := buildLoadSwitches(plan, nil)
	if err != nil {
		t.Fatalf("build load switches: %v", err)
	}
	loadResp, err := client.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: string(art.manifestBytes),
		BindingJson:  string(art.bindingBytes),
		PrefillGraph: art.prefillBytes,
		DecodeGraph:  art.decodeBytes,
		Plan:         switches,
		PlanFile:     plan,
	})
	if err != nil {
		t.Fatalf("LoadModel failed: %v; logs: %s", err, logs.String())
	}
	if !loadResp.GetSuccess() {
		t.Fatalf("LoadModel returned success=false; logs: %s", logs.String())
	}

	hydrated := waitForModelLoaded(t, ctx, client, logs)
	sess, err := client.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("NewSession failed: %v; logs: %s", err, logs.String())
	}
	tokens, observed := streamExecuteTokens(t, ctx, client, sess.GetSessionId(), prompt, maxNewTokens, logs)
	peakGPU, medianMs := readRunRecordStats(t, recordPath)
	return executorRunResult{
		tokens:         tokens,
		peakGPUBytes:   peakGPU,
		medianStepMs:   medianMs,
		bytesHydrated:  hydrated,
		observedBodies: observed,
	}
}

func startPackageCaptureStore(t *testing.T, outDir string) *httptest.Server {
	t.Helper()
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", outDir, err)
	}
	var mu sync.Mutex
	blobs := make(map[string][]byte)
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := strings.TrimPrefix(r.URL.Path, "/v2/")
		switch {
		case r.Method == http.MethodHead && strings.Contains(path, "/blobs/"):
			digest := path[strings.LastIndex(path, "/")+1:]
			mu.Lock()
			_, ok := blobs[digest]
			mu.Unlock()
			if ok {
				w.WriteHeader(http.StatusOK)
				return
			}
			http.NotFound(w, r)
		case r.Method == http.MethodPost && strings.Contains(path, "/blobs/uploads/"):
			digest := r.URL.Query().Get("digest")
			data, err := io.ReadAll(r.Body)
			if err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			mu.Lock()
			blobs[digest] = data
			mu.Unlock()
			w.WriteHeader(http.StatusCreated)
		case r.Method == http.MethodPut && strings.Contains(path, "/manifests/"):
			data, err := io.ReadAll(r.Body)
			if err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			var m weightstore.Manifest
			if err := json.Unmarshal(data, &m); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			for _, layer := range m.Layers {
				title := layer.Annotations["org.opencontainers.image.title"]
				if title == "" {
					continue
				}
				mu.Lock()
				blob, ok := blobs[layer.Digest]
				mu.Unlock()
				if !ok {
					http.Error(w, "missing blob "+layer.Digest, http.StatusBadRequest)
					return
				}
				dst := filepath.Join(outDir, filepath.Base(title))
				if err := os.WriteFile(dst, blob, 0o600); err != nil {
					http.Error(w, err.Error(), http.StatusInternalServerError)
					return
				}
			}
			w.WriteHeader(http.StatusCreated)
		default:
			http.NotFound(w, r)
		}
	}))
}

func waitForTestCompilerReady(t *testing.T, ctx context.Context, conn *grpc.ClientConn, addr string, logs *bytes.Buffer) {
	t.Helper()
	healthClient := grpc_health_v1.NewHealthClient(conn)
	deadline := time.Now().Add(30 * time.Second)
	for {
		callCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
		resp, err := healthClient.Check(callCtx, &grpc_health_v1.HealthCheckRequest{})
		cancel()
		if err == nil && resp.GetStatus() == grpc_health_v1.HealthCheckResponse_SERVING {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("compiler server did not become ready at %s: %v; logs: %s", addr, err, logs.String())
		}
		time.Sleep(150 * time.Millisecond)
	}
}

func compileSpeedPackages(
	t *testing.T,
	ctx context.Context,
	pythonExe string,
	artDir string,
	outDir string,
	plan *planpb.PlanFile,
	pkgs []*planpb.Package,
	machineKind string,
	device string,
) {
	t.Helper()
	if len(pkgs) == 0 {
		return
	}
	const (
		modelName   = "tiny-qwen3-moe-int4"
		artifactRef = "vxpu-artifacts/tiny-qwen3-moe-int4:test"
	)
	storeSrv := startPackageCaptureStore(t, outDir)
	defer storeSrv.Close()

	port := reserveLoopbackPort(t)
	cmd := exec.CommandContext(
		ctx,
		pythonExe, "-m", "vxpu.compile_server",
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--modelstore", storeSrv.URL,
		"--artifact", artDir,
		"--artifact-ref", artifactRef,
		"--software-version", plan.GetTreeCommit(),
	)
	var logs bytes.Buffer
	cmd.Stdout = &logs
	cmd.Stderr = &logs
	cmd.Env = append(os.Environ(), "PYTHONUNBUFFERED=1")
	if err := cmd.Start(); err != nil {
		t.Fatalf("start vxpu.compile_server: %v", err)
	}
	defer func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
		}
		_ = cmd.Wait()
	}()

	addr := fmt.Sprintf("127.0.0.1:%d", port)
	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("dial compiler %s: %v", addr, err)
	}
	defer func() {
		_ = conn.Close()
	}()
	waitForTestCompilerReady(t, ctx, conn, addr, &logs)

	client := pb.NewCompilerClient(conn)
	resp, err := client.Compile(ctx, &pb.CompileRequest{
		Model:           modelName,
		Artifact:        artifactRef,
		Plan:            plan,
		MachineKind:     machineKind,
		SoftwareVersion: plan.GetTreeCommit(),
		Device:          device,
		ParallelBuilds:  1,
		Packages:        pkgs,
	})
	if err != nil {
		t.Fatalf("Compiler.Compile failed: %v; logs: %s", err, logs.String())
	}
	report := resp.GetReport()
	if report == nil {
		t.Fatalf("Compiler.Compile returned nil report; logs: %s", logs.String())
	}
	if len(report.GetFailed()) > 0 {
		t.Fatalf("Compiler.Compile reported failures: %v; logs: %s", report.GetFailed(), logs.String())
	}
	if len(report.GetPresent()) != len(pkgs) {
		t.Fatalf("Compiler.Compile reported %d present packages, want %d; logs: %s", len(report.GetPresent()), len(pkgs), logs.String())
	}
	for _, pkg := range pkgs {
		pt2Path := filepath.Join(outDir, pkg.GetKey()+".pt2")
		if info, err := os.Stat(pt2Path); err != nil || info.Size() == 0 {
			t.Fatalf("expected compiled package %s at %s (err=%v); logs: %s", pkg.GetName(), pt2Path, err, logs.String())
		}
	}
}

func exportTinyQwen3MoeArtifact(t *testing.T, ctx context.Context, pythonExe string, fixtureArgs ...string) (string, string) {
	t.Helper()
	td := t.TempDir()
	ckptDir := filepath.Join(td, "ckpt")
	artDir := filepath.Join(td, "artifact")

	genArgs := append([]string{"-m", "vxpu.fixtures.tiny_qwen3_moe", ckptDir}, fixtureArgs...)
	if out, err := exec.CommandContext(ctx, pythonExe, genArgs...).CombinedOutput(); err != nil {
		t.Fatalf("generate tiny_qwen3_moe fixture failed: %v; output: %s", err, string(out))
	}
	exportCmd := exec.CommandContext(ctx, pythonExe, "-m", "vxpu.export", ckptDir, "-o", artDir, "--max-cache-len", "64")
	if out, err := exportCmd.CombinedOutput(); err != nil {
		t.Fatalf("vxpu.export failed: %v; output: %s", err, string(out))
	}
	return ckptDir, artDir
}

func exportMultiShardFixture(t *testing.T, ctx context.Context, pythonExe string, fixtureArgs []string) exportedArtifactFiles {
	t.Helper()
	ckptDir, artDir := exportTinyQwen3MoeArtifact(t, ctx, pythonExe, fixtureArgs...)
	if _, err := os.Stat(filepath.Join(ckptDir, "model.safetensors.index.json")); err != nil {
		t.Fatalf("expected model.safetensors.index.json in %s: %v", ckptDir, err)
	}
	readArtifactFile := func(name string) []byte {
		data, err := os.ReadFile(filepath.Join(artDir, name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		return data
	}
	return exportedArtifactFiles{
		dir:           artDir,
		manifestBytes: readArtifactFile("manifest.json"),
		bindingBytes:  readArtifactFile("binding.json"),
		prefillBytes:  readArtifactFile("prefill.pt2"),
		decodeBytes:   readArtifactFile("decode.pt2"),
	}
}

func clonePlainTorchPlan(t *testing.T, src *planpb.PlanFile) *planpb.PlanFile {
	t.Helper()
	out := proto.CloneOf(src)
	out.PlanHash = ""
	for _, prog := range out.Programs {
		for _, seg := range prog.Segments {
			seg.Run = planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH
			seg.PackageKey = ""
		}
	}
	if err := kernelplan.EnsurePlanIdentity(out); err != nil {
		t.Fatalf("EnsurePlanIdentity failed: %v", err)
	}
	return out
}

func assertSpeedPlanInt4Sites(t *testing.T, plan *planpb.PlanFile, device string) (int, int, int) {
	t.Helper()
	prog := kernelplan.PrimaryProgram(plan)
	if prog == nil {
		t.Fatal("speed plan has no primary program")
	}
	siteBody := make(map[string]string, len(prog.Sites))
	for _, s := range prog.Sites {
		if s != nil {
			siteBody[s.GetId()] = s.GetBody()
		}
	}
	var linearSites, moeSites, routerSites, gqaSites int
	for _, seg := range prog.Segments {
		for _, cs := range seg.GetCallSites() {
			body := siteBody[cs.GetNode()]
			switch cs.GetOp() {
			case "vxpu::int4_linear":
				linearSites++
				if device == "cuda" && body != "gpu_triton" {
					t.Fatalf("speed plan selected body %q for vxpu::int4_linear site %s on CUDA, want gpu_triton", body, cs.GetNode())
				}
			case "vxpu::int4_moe":
				moeSites++
				if device == "cuda" && body != "gpu_triton" {
					t.Fatalf("speed plan selected body %q for vxpu::int4_moe site %s on CUDA, want gpu_triton", body, cs.GetNode())
				}
			case "vxpu::fused_add_rmsnorm", "vxpu::fused_qk_norm_rope":
				if device == "cuda" && body != "gpu_triton" {
					t.Fatalf("speed plan selected body %q for %s site %s on CUDA, want gpu_triton", body, cs.GetOp(), cs.GetNode())
				}
			case "vxpu::moe_topk_softmax":
				routerSites++
				if device == "cuda" && body != "gpu_triton" {
					t.Fatalf("speed plan selected body %q for vxpu::moe_topk_softmax site %s on CUDA, want gpu_triton", body, cs.GetNode())
				}
			case "vxpu::paged_kv_write", "vxpu::paged_gqa_attention":
				gqaSites++
				if device == "cuda" && body != "gpu_triton" {
					t.Fatalf("speed plan selected body %q for %s site %s on CUDA, want gpu_triton", body, cs.GetOp(), cs.GetNode())
				}
			}
		}
	}
	if linearSites == 0 || moeSites == 0 || routerSites == 0 || gqaSites == 0 {
		t.Fatalf("expected vxpu::int4_linear, vxpu::int4_moe, vxpu::moe_topk_softmax, and paged KV sites in speed plan, got linear=%d moe=%d router=%d paged_kv=%d", linearSites, moeSites, routerSites, gqaSites)
	}
	return linearSites, moeSites, routerSites
}

func emitPlansForMultiShardCase(
	t *testing.T,
	ctx context.Context,
	pythonExe string,
	art exportedArtifactFiles,
	aotiDir string,
	machineKind string,
	device string,
) (*planpb.PlanFile, *planpb.PlanFile, int, int, int) {
	t.Helper()
	const treeCommit = "test-multishard-int4"
	refTable := &planpb.KernelTable{
		Sites: []*planpb.SiteEntry{
			{Op: "vxpu::int4_linear", Impl: "reference"},
			{Op: "vxpu::int4_moe", Impl: "reference"},
			{Op: "vxpu::fused_add_rmsnorm", Impl: "reference"},
			{Op: "vxpu::fused_qk_norm_rope", Impl: "reference"},
			{Op: "vxpu::moe_topk_softmax", Impl: "reference"},
			{Op: "vxpu::paged_kv_write", Impl: "reference"},
			{Op: "vxpu::paged_gqa_attention", Impl: "reference"},
		},
	}
	passPlan, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
		ManifestBytes: art.manifestBytes,
		BindingBytes:  art.bindingBytes,
		DecodeGraph:   art.decodeBytes,
		TreeCommit:    treeCommit,
		MachineKind:   machineKind,
		Goal:          planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH,
		Table:         refTable,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(pass-through) failed: %v", err)
	}
	passPlan = clonePlainTorchPlan(t, passPlan)

	speedPlan, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
		ManifestBytes: art.manifestBytes,
		BindingBytes:  art.bindingBytes,
		DecodeGraph:   art.decodeBytes,
		TreeCommit:    treeCommit,
		MachineKind:   machineKind,
		Goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(speed) failed: %v", err)
	}
	linearSites, moeSites, routerSites := assertSpeedPlanInt4Sites(t, speedPlan, device)

	pkgs, err := kernelplan.RequiredPackages(speedPlan, kernelplan.PrimaryProgram(speedPlan).GetSegments(), machineKind)
	if err != nil {
		t.Fatalf("RequiredPackages failed: %v", err)
	}
	if device == "cuda" {
		if len(pkgs) == 0 {
			t.Fatal("expected non-empty compiled packages for CUDA --goal=speed plan")
		}
		compileSpeedPackages(t, ctx, pythonExe, art.dir, aotiDir, speedPlan, pkgs, machineKind, device)
	} else {
		// On CPU, run segments in plain torch so CI does not require a C++ AOTI toolchain.
		speedPlan = clonePlainTorchPlan(t, speedPlan)
	}
	return passPlan, speedPlan, linearSites, moeSites, routerSites
}

func runMultiShardInt4Case(
	t *testing.T,
	pythonExe string,
	device string,
	machineKind string,
	caseName string,
	fixtureArgs []string,
) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
	defer cancel()

	art := exportMultiShardFixture(t, ctx, pythonExe, fixtureArgs)
	artifact, err := ReadArtifact(art.manifestBytes, art.bindingBytes)
	if err != nil {
		t.Fatalf("ReadArtifact failed: %v", err)
	}
	if artifact.DenseBytes <= 0 {
		t.Fatalf("expected positive DenseBytes from multi-shard artifact, got %d", artifact.DenseBytes)
	}

	aotiDir := filepath.Join(t.TempDir(), "aoti")
	passPlan, speedPlan, linearSites, moeSites, routerSites := emitPlansForMultiShardCase(t, ctx, pythonExe, art, aotiDir, machineKind, device)

	// Avoid prompts that hit exact bf16 ties in the tiny fixture's MoE top-k router.
	prompt := []int32{2, 13, 29, 41}
	const maxNewTokens = int32(6)
	passRes := runPlanThroughExecutor(t, ctx, pythonExe, device, "", art, passPlan, prompt, maxNewTokens)
	for _, op := range []string{"vxpu::int4_linear", "vxpu::int4_moe", "vxpu::fused_add_rmsnorm", "vxpu::fused_qk_norm_rope", "vxpu::moe_topk_softmax", "vxpu::paged_kv_write", "vxpu::paged_gqa_attention"} {
		if got := passRes.observedBodies[op]; !reflect.DeepEqual(got, []string{"reference"}) {
			t.Fatalf("reference run observed bodies %v for %s, want [reference]", got, op)
		}
	}
	speedRes := runPlanThroughExecutor(t, ctx, pythonExe, device, aotiDir, art, speedPlan, prompt, maxNewTokens)

	if int32(len(speedRes.tokens)) != maxNewTokens {
		t.Fatalf("got %d tokens, want %d (tokens=%v)", len(speedRes.tokens), maxNewTokens, speedRes.tokens)
	}
	if !reflect.DeepEqual(passRes.tokens, speedRes.tokens) {
		t.Fatalf("token mismatch between reference %v and --goal=speed %v", passRes.tokens, speedRes.tokens)
	}

	vramOverheadBytes := int64(0)
	if speedRes.peakGPUBytes > 0 {
		vramOverheadBytes = speedRes.peakGPUBytes - artifact.DenseBytes
	}
	t.Logf(
		"device=%s case=%s sites(int4_linear=%d,int4_moe=%d,moe_topk_softmax=%d) weight_bytes=%d hydrated_bytes=%d pass_peak_gpu_bytes=%d speed_peak_gpu_bytes=%d speed_vram_overhead_bytes=%d pass_ms=%.3f speed_ms=%.3f tokens=%v",
		device, caseName, linearSites, moeSites, routerSites, artifact.DenseBytes, speedRes.bytesHydrated,
		passRes.peakGPUBytes, speedRes.peakGPUBytes, vramOverheadBytes,
		passRes.medianStepMs, speedRes.medianStepMs, speedRes.tokens,
	)

	if device == "cuda" {
		const l4VRAMBytes = int64(24) << 30
		if speedRes.peakGPUBytes <= 0 {
			t.Fatalf("expected positive peak GPU memory on CUDA, got %d", speedRes.peakGPUBytes)
		}
		if speedRes.peakGPUBytes >= l4VRAMBytes {
			t.Fatalf("peak GPU memory %d exceeds 24 GB L4 budget", speedRes.peakGPUBytes)
		}
		if !strings.HasPrefix(machineKind, "gpu:") {
			t.Fatalf("unexpected GPU machineKind %q", machineKind)
		}
	}
}

func TestMultiShardInt4PlanAndExecute(t *testing.T) {
	pythonExe := findPythonExecutable()
	checkCmd := exec.Command(pythonExe, "-c", "import torch, vxpu.export, vxpu.server, vxpu.fixtures.tiny_qwen3_moe")
	if out, err := checkCmd.CombinedOutput(); err != nil {
		if os.Getenv("VXPU_REQUIRE_MODEL_SOURCE") == "1" {
			t.Fatalf("python with vxpu executor and fixture not available (%s): %v; output: %s", pythonExe, err, string(out))
		}
		t.Skipf("python with vxpu executor and fixture not available (%s): %v", pythonExe, err)
	}

	device := "cpu"
	machineKind := "cpu:test:avx512"
	if pythonHasCUDA(pythonExe) {
		device = "cuda"
		machineKind = "gpu:l4"
	} else if os.Getenv("VXPU_REQUIRE_CUDA") == "1" {
		t.Fatal("VXPU_REQUIRE_CUDA=1 is set but CUDA is not available")
	}

	cases := []struct {
		name string
		args []string
	}{
		{name: "awq_multishard", args: []string{"awq", "--shards", "3"}},
		{name: "gptq_sym_multishard", args: []string{"gptq", "--shards", "3", "--sym"}},
		{name: "awq_prestacked_multishard", args: []string{"awq", "--shards", "3", "--prestacked"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runMultiShardInt4Case(t, pythonExe, device, machineKind, tc.name, tc.args)
		})
	}
}
