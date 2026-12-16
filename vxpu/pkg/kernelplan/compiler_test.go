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

package kernelplan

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
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/health"
	"google.golang.org/grpc/health/grpc_health_v1"

	"github.com/gke-labs/generation-ai/vxpu/pkg/agent"
	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/mtls"
	"github.com/gke-labs/generation-ai/vxpu/pkg/pki"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

func fakeModelstoreServer(t *testing.T) *httptest.Server {
	t.Helper()
	blobs := map[string][]byte{}
	manifests := map[string][]byte{}
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if sha, ok := strings.CutPrefix(r.URL.Path, "/blobs/"); ok {
			if data, ok := blobs["sha256:"+sha]; ok {
				if r.Method == http.MethodHead {
					w.WriteHeader(http.StatusOK)
				} else {
					_, _ = w.Write(data)
				}
				return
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
				if r.Method == http.MethodHead {
					w.WriteHeader(http.StatusOK)
				} else {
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
				if r.Method == http.MethodHead {
					w.WriteHeader(http.StatusOK)
				} else {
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

func fakePutArtifact(t *testing.T, storeURL, repo, tag, artDir string) {
	t.Helper()
	var layers []weightstore.Layer
	for _, name := range []string{"manifest.json", "binding.json", "decode.pt2"} {
		data, err := os.ReadFile(filepath.Join(artDir, name))
		if err != nil {
			if os.IsNotExist(err) && name != "decode.pt2" {
				continue
			}
			t.Fatalf("read %s: %v", name, err)
		}
		digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, fmt.Sprintf("%s/v2/%s/blobs/uploads/?digest=%s", storeURL, repo, digest), bytes.NewReader(data))
		if err != nil {
			t.Fatalf("upload req %s: %v", name, err)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil || resp.StatusCode != http.StatusCreated {
			t.Fatalf("upload blob %s: %v", name, err)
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
		t.Fatalf("put manifest: %v", err)
	}
	_ = resp.Body.Close()
}

type bodyOutcomeKey struct {
	op              string
	body            string
	machineKind     string
	softwareVersion string
}

type testStore struct {
	mu           sync.Mutex
	failures     map[string]*planpb.CompileFailure
	packages     map[string]bool
	bodyOutcomes map[bodyOutcomeKey]*planpb.BodyCompileOutcome
}

func newTestStore() *testStore {
	return &testStore{
		failures:     make(map[string]*planpb.CompileFailure),
		packages:     make(map[string]bool),
		bodyOutcomes: make(map[bodyOutcomeKey]*planpb.BodyCompileOutcome),
	}
}

func (s *testStore) HasPackage(ctx context.Context, model, key string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.packages[key], nil
}

func (s *testStore) RecordCompileFailure(ctx context.Context, model string, fail *planpb.CompileFailure) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if fail != nil && fail.GetPackage() != nil {
		s.failures[fail.GetPackage().GetKey()] = fail
	}
	return nil
}

func (s *testStore) ClearCompileFailure(ctx context.Context, model, key string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.failures, key)
	return nil
}

func (s *testStore) GetCompileFailure(ctx context.Context, model, key string) (*planpb.CompileFailure, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	fail, ok := s.failures[key]
	if !ok {
		return nil, errors.New("not found")
	}
	return fail, nil
}

func (s *testStore) GetBodyCompileOutcome(ctx context.Context, op, body, machineKind, softwareVersion string) (*planpb.BodyCompileOutcome, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.bodyOutcomes[bodyOutcomeKey{
		op:              op,
		body:            body,
		machineKind:     machineKind,
		softwareVersion: softwareVersion,
	}], nil
}

func (s *testStore) RecordBodyCompileOutcome(ctx context.Context, outcome *planpb.BodyCompileOutcome) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if outcome == nil {
		return nil
	}
	s.bodyOutcomes[bodyOutcomeKey{
		op:              outcome.GetOp(),
		body:            outcome.GetBody(),
		machineKind:     outcome.GetMachineKind(),
		softwareVersion: outcome.GetSoftwareVersion(),
	}] = outcome
	return nil
}

func (s *testStore) ListBodyCompileOutcomes(ctx context.Context, machineKind string) ([]*planpb.BodyCompileOutcome, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []*planpb.BodyCompileOutcome
	for k, v := range s.bodyOutcomes {
		if machineKind == "" || k.machineKind == machineKind {
			out = append(out, v)
		}
	}
	return out, nil
}

func findPythonBin(root string) string {
	if py := os.Getenv("VXPU_PYTHON"); py != "" {
		return py
	}
	if venv := os.Getenv("VIRTUAL_ENV"); venv != "" {
		py := filepath.Join(venv, "bin/python")
		if _, err := os.Stat(py); err == nil {
			return py
		}
	}
	if root != "" {
		venvPy := filepath.Join(root, ".venv/bin/python")
		if _, err := os.Stat(venvPy); err == nil {
			return venvPy
		}
	}
	if py, err := exec.LookPath("python3"); err == nil {
		return py
	}
	return "python3"
}

func startRealAgentServer(t *testing.T, root, pyBin string, store *weightstore.Client, customProcs map[string]agent.ProcessConfig) (pb.AgentClient, *agent.Server, func()) {
	t.Helper()
	workDir := t.TempDir()
	procs := customProcs
	if procs == nil {
		procs = agent.DefaultProcesses()
		cfg := procs["compiler"]
		cfg.Binary = pyBin
		if root != "" {
			cfg.Env = append(cfg.Env, "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
			venvBin := filepath.Join(root, ".venv/bin")
			if _, err := os.Stat(venvBin); err == nil {
				cfg.Env = append(cfg.Env, "PATH="+venvBin+":"+os.Getenv("PATH"))
			}
		}
		procs["compiler"] = cfg
	}

	srv, err := agent.NewServer("", workDir, store)
	if err != nil {
		t.Fatalf("agent.NewServer: %v", err)
	}
	srv.Host = "127.0.0.1"
	srv.Processes = procs

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen failed: %v", err)
	}
	grpcSrv := grpc.NewServer()
	pb.RegisterAgentServer(grpcSrv, srv)
	go func() {
		_ = grpcSrv.Serve(lis)
	}()

	conn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("dial agent failed: %v", err)
	}
	client := pb.NewAgentClient(conn)

	cleanup := func() {
		_ = conn.Close()
		srv.Stop()
		grpcSrv.Stop()
		_ = lis.Close()
	}
	return client, srv, cleanup
}

func isCUDASupported(pyBin string) bool {
	cmd := exec.Command(pyBin, "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)")
	return cmd.Run() == nil
}

// TestCompilerClient_ThroughRealAgentAndService verifies the compiler client against
// a real agent starting the real Python compiler service process on the tiny DeepSeek model.
// Where a skip is a failure: when VXPU_REQUIRE_MODEL_SOURCE=1, any missing dependency fails.
func TestCompilerClient_ThroughRealAgentAndService(t *testing.T) {
	root := findGitRoot()
	pyBin := findPythonBin(root)

	if root != "" {
		submoduleCheck := filepath.Join(root, "vxpu/third_party/deepseek_v41/inference/model.py")
		if _, err := os.Stat(submoduleCheck); err != nil {
			if os.Getenv("VXPU_REQUIRE_MODEL_SOURCE") == "1" {
				t.Fatalf("deepseek_v41 model source is absent (expected at %s)", submoduleCheck)
			}
			t.Skipf("deepseek_v41 model source is absent (expected at %s)", submoduleCheck)
		}
	}

	ts := fakeModelstoreServer(t)
	defer ts.Close()

	agentStore := weightstore.New(ts.URL)
	artDir := getTinyDeepSeekArtifactDir(t)
	artRepo := weightstore.ArtifactRepository("test-model")
	artTag := "v1"
	fakePutArtifact(t, ts.URL, artRepo, artTag, artDir)
	artRef := artRepo + ":" + artTag

	agentClient, srv, cleanup := startRealAgentServer(t, root, pyBin, agentStore, nil)
	defer cleanup()
	srv.SoftwareVersion = "test-software-v1"

	store := newTestStore()
	client := NewCompilerClient(agentClient, store)

	device := "cpu"
	machineKind := "cpu:test:avx512"
	if isCUDASupported(pyBin) {
		device = "cuda"
		machineKind = "gpu:nvidia l4"
	}

	manifestBytes, err := os.ReadFile(filepath.Join(artDir, "manifest.json"))
	if err != nil {
		t.Fatalf("read manifest.json: %v", err)
	}
	bindingBytes, err := os.ReadFile(filepath.Join(artDir, "binding.json"))
	if err != nil {
		t.Fatalf("read binding.json: %v", err)
	}
	decodeGraph, err := os.ReadFile(filepath.Join(artDir, "decode.pt2"))
	if err != nil {
		t.Fatalf("read decode.pt2: %v", err)
	}
	planFile, err := PlanArtifact(t.Context(), EmitOptions{
		ManifestBytes: manifestBytes,
		BindingBytes:  bindingBytes,
		DecodeGraph:   decodeGraph,
		TreeCommit:    "test-software-v1",
		MachineKind:   machineKind,
	})
	if err != nil {
		t.Fatalf("PlanArtifact: %v", err)
	}

	pkgs := []*planpb.Package{
		{Name: "submod_2", Key: "key_submod_2_test"},
	}
	if device == "cpu" {
		// On CPU, also test toolchain failure reporting with submod_6 (Float8 C++ error).
		// On GPU (L4), building one small segment (submod_2) is sufficient to show the full service path.
		pkgs = append(pkgs, &planpb.Package{Name: "submod_6", Key: "key_submod_6_fail"})
	}

	req := &pb.CompileRequest{
		Artifact:        artRef,
		Plan:            planFile,
		MachineKind:     machineKind,
		SoftwareVersion: "test-software-v1",
		Device:          device,
		Packages:        pkgs,
	}

	report, err := client.Compile(t.Context(), "test-model", req)
	if err != nil {
		t.Fatalf("Compile failed: %v", err)
	}

	// Verify build outcome for submod_2.
	var foundSubmod2 bool
	for _, p := range report.GetPresent() {
		if p.GetName() == "submod_2" {
			foundSubmod2 = true
			break
		}
	}
	if !foundSubmod2 {
		t.Fatalf("expected package submod_2 present in report: %v", report.GetPresent())
	}
	if ok, err := agentStore.HasPackage(t.Context(), "test-model", "key_submod_2_test"); err != nil || !ok {
		t.Fatalf("expected compiled package key_submod_2_test in store: ok=%v err=%v", ok, err)
	}

	// On CPU, submod_6 fails toolchain compilation as a result (not an RPC error),
	// and isolating its distinct bodies records every body as compiling rather than
	// blaming a body for the non-body Float8_e8m0fnu failure.
	if device == "cpu" {
		var foundSubmod6 bool
		for _, f := range report.GetFailed() {
			if f.GetPackage().GetName() == "submod_6" {
				foundSubmod6 = true
				if f.GetReason() == "" {
					t.Errorf("expected non-empty compile failure reason for submod_6")
				}
				break
			}
		}
		if !foundSubmod6 {
			t.Fatalf("expected package submod_6 in failed report on CPU: %v", report.GetFailed())
		}
		// Verify failure recorded in store.
		storedFail, err := store.GetCompileFailure(t.Context(), "test-model", "key_submod_6_fail")
		if err != nil || storedFail == nil {
			t.Errorf("expected compile failure recorded in store, got: %v", storedFail)
		}
		submod6Targets := segmentBodyTargets(PrimaryProgram(planFile), "submod_6")
		if len(submod6Targets) == 0 {
			t.Fatalf("expected submod_6 to have chosen bodies in emitted plan")
		}
		for _, target := range submod6Targets {
			outcome, err := store.GetBodyCompileOutcome(t.Context(), target.GetOp(), target.GetBody(), machineKind, "test-software-v1")
			if err != nil || outcome == nil {
				t.Errorf("expected body compile outcome recorded for %s/%s, got outcome=%v err=%v", target.GetOp(), target.GetBody(), outcome, err)
				continue
			}
			if !outcome.GetCompiled() {
				t.Errorf("expected %s/%s to compile in isolation on CPU, got failure: %s", target.GetOp(), target.GetBody(), outcome.GetReason())
			}
		}
	}

	// 3. Process stopped after success/failure completion.
	listResp, err := agentClient.ListProcesses(t.Context(), &pb.ListProcessesRequest{})
	if err != nil {
		t.Fatalf("ListProcesses failed: %v", err)
	}
	for _, p := range listResp.GetProcesses() {
		if p.GetProcess() == "compiler" && p.GetState() == "running" {
			t.Errorf("expected compiler process %s stopped after compile, got running", p.GetId())
		}
	}

	// 4. Process stopped after cancellation:
	cancelCtx, cancelFn := context.WithCancel(t.Context())
	cancelDone := make(chan error, 1)
	go func() {
		cancelDone <- func() error {
			_, err := client.Compile(cancelCtx, "test-model", req)
			return err
		}()
	}()

	time.Sleep(100 * time.Millisecond)
	cancelFn()

	cancelErr := <-cancelDone
	if cancelErr == nil || !errors.Is(cancelErr, context.Canceled) && !strings.Contains(cancelErr.Error(), "context canceled") {
		t.Errorf("expected context canceled error, got: %v", cancelErr)
	}

	// Verify process stopped on agent after cancellation.
	time.Sleep(200 * time.Millisecond)
	listRespCancel, err := agentClient.ListProcesses(t.Context(), &pb.ListProcessesRequest{})
	if err != nil {
		t.Fatalf("ListProcesses failed: %v", err)
	}
	for _, p := range listRespCancel.GetProcesses() {
		if p.GetProcess() == "compiler" && p.GetState() == "running" {
			t.Errorf("expected compiler process %s stopped after cancellation, got running", p.GetId())
		}
	}

	_ = srv
}

// TestCompilerClient_ProcessExitsBeforeServing verifies that a process that terminates
// before serving is reported immediately with the agent's exit status and output tail.
func TestCompilerClient_ProcessExitsBeforeServing(t *testing.T) {
	root := findGitRoot()
	pyBin := findPythonBin(root)

	// Custom process config that exits immediately with code 42 and prints an error message.
	badProcs := map[string]agent.ProcessConfig{
		"compiler": {
			Binary: pyBin,
			Args:   []string{"-c", "import sys; sys.stderr.write('fatal: missing required library libcuda.so.1\\n'); sys.exit(42)"},
			Serves: true,
		},
	}

	agentClient, _, cleanup := startRealAgentServer(t, root, pyBin, nil, badProcs)
	defer cleanup()

	store := newTestStore()
	client := NewCompilerClient(agentClient, store)
	req := &pb.CompileRequest{
		MachineKind: "gpu:l4",
		Packages: []*planpb.Package{
			{Name: "submod_0", Key: "key_0"},
		},
	}

	start := time.Now()
	_, err := client.Compile(t.Context(), "test-model", req)
	elapsed := time.Since(start)

	if err == nil {
		t.Fatal("expected error for process that exited before serving, got nil")
	}
	// Verify immediate reporting without waiting for a timeout.
	if elapsed > 3*time.Second {
		t.Errorf("expected immediate error reporting, but took %v", elapsed)
	}
	if !strings.Contains(err.Error(), "exit code 42") {
		t.Errorf("expected error to contain exit code 42, got: %v", err)
	}
	if !strings.Contains(err.Error(), "libcuda.so.1") {
		t.Errorf("expected error to contain output tail, got: %v", err)
	}
}

// TestCompilerClient_FailedStopSeparatedFromWaiters verifies that when a compilation succeeds
// but the agent fails to stop the compiler process during cleanup, waiting callers share the
// successful compilation verdict while only the leader caller receives the cleanup error.
func TestCompilerClient_FailedStopSeparatedFromWaiters(t *testing.T) {
	ctx := t.Context()
	fakeComp := &fakeTestCompiler{}
	endpoint, cleanupServer := startFakeCompilerServer(t, fakeComp)
	defer cleanupServer()

	compileStarted := make(chan struct{})
	unblockCompile := make(chan struct{})

	fakeComp.compileHook = func(req *pb.CompileRequest) (*pb.CompileResponse, error) {
		select {
		case <-compileStarted:
		default:
			close(compileStarted)
		}
		<-unblockCompile
		return &pb.CompileResponse{
			Report: &planpb.PackageReport{
				Present: []*planpb.Package{
					{Name: "submod_2", Key: "shared_key"},
				},
				MachineKind: req.GetMachineKind(),
			},
		}, nil
	}

	agentMock := newMockAgent()
	agentMock.startHook = func(id string) (*pb.ProcessStatus, error) {
		return &pb.ProcessStatus{
			Id:       id,
			Process:  "compiler",
			State:    "running",
			Endpoint: endpoint,
		}, nil
	}
	// StopProcess fails during cleanup for the leader process!
	agentMock.stopHook = func(id string) error {
		return errors.New("agent simulated StopProcess failure")
	}

	store := newTestStore()
	client := NewCompilerClient(agentMock, store)

	req := &pb.CompileRequest{
		Artifact:        "vxpu-artifacts/test-model:v1",
		Plan:            &planpb.PlanFile{},
		MachineKind:     "cpu:test",
		SoftwareVersion: "v1",
		Device:          "cpu",
		Packages: []*planpb.Package{
			{Name: "submod_2", Key: "shared_key"},
		},
	}

	var wg sync.WaitGroup
	var rep2 *planpb.PackageReport
	var err1, err2 error

	wg.Add(2)
	go func() {
		defer wg.Done()
		_, err1 = client.Compile(ctx, "test-model", req)
	}()

	<-compileStarted

	go func() {
		defer wg.Done()
		rep2, err2 = client.Compile(ctx, "test-model", req)
	}()

	time.Sleep(50 * time.Millisecond)
	close(unblockCompile)
	wg.Wait()

	// Leader received the failed stop error.
	if err1 == nil || !strings.Contains(err1.Error(), "simulated StopProcess failure") {
		t.Fatalf("expected leader to receive StopProcess cleanup failure, got: %v", err1)
	}

	// Waiter shared the successful build verdict without failing!
	if err2 != nil {
		t.Fatalf("expected waiter to receive successful verdict, got err: %v", err2)
	}
	if len(rep2.GetPresent()) != 1 || rep2.GetPresent()[0].GetKey() != "shared_key" {
		t.Errorf("waiter report mismatch: %v", rep2)
	}
}

// TestCompilerClient_DeduplicationSharedVerdict verifies that concurrent requests
// for identical compilation inputs share the in-flight attempt and receive the shared verdict.
func TestCompilerClient_DeduplicationSharedVerdict(t *testing.T) {
	ctx := t.Context()
	fakeComp := &fakeTestCompiler{}
	endpoint, cleanupServer := startFakeCompilerServer(t, fakeComp)
	defer cleanupServer()

	compileStarted := make(chan struct{})
	unblockCompile := make(chan struct{})

	fakeComp.compileHook = func(req *pb.CompileRequest) (*pb.CompileResponse, error) {
		select {
		case <-compileStarted:
		default:
			close(compileStarted)
		}
		<-unblockCompile
		return &pb.CompileResponse{
			Report: &planpb.PackageReport{
				Present: []*planpb.Package{
					{Name: "submod_2", Key: "shared_key"},
				},
				MachineKind: req.GetMachineKind(),
			},
		}, nil
	}

	agentMock := newMockAgent()
	agentMock.startHook = func(id string) (*pb.ProcessStatus, error) {
		return &pb.ProcessStatus{
			Id:       id,
			Process:  "compiler",
			State:    "running",
			Endpoint: endpoint,
		}, nil
	}

	store := newTestStore()
	client := NewCompilerClient(agentMock, store)

	req := &pb.CompileRequest{
		Artifact:        "vxpu-artifacts/test-model:v1",
		Plan:            &planpb.PlanFile{},
		MachineKind:     "cpu:test",
		SoftwareVersion: "v1",
		Device:          "cpu",
		Packages: []*planpb.Package{
			{Name: "submod_2", Key: "shared_key"},
		},
	}

	var wg sync.WaitGroup
	var rep1, rep2 *planpb.PackageReport
	var err1, err2 error

	wg.Add(2)
	go func() {
		defer wg.Done()
		rep1, err1 = client.Compile(ctx, "test-model", req)
	}()

	<-compileStarted

	go func() {
		defer wg.Done()
		rep2, err2 = client.Compile(ctx, "test-model", req)
	}()

	time.Sleep(50 * time.Millisecond)
	close(unblockCompile)
	wg.Wait()

	if err1 != nil {
		t.Fatalf("caller 1 failed: %v", err1)
	}
	if err2 != nil {
		t.Fatalf("caller 2 failed: %v", err2)
	}

	if len(rep1.GetPresent()) != 1 || rep1.GetPresent()[0].GetKey() != "shared_key" {
		t.Errorf("rep1 mismatch: %v", rep1)
	}
	if len(rep2.GetPresent()) != 1 || rep2.GetPresent()[0].GetKey() != "shared_key" {
		t.Errorf("rep2 mismatch: %v", rep2)
	}

	if fakeComp.calls() != 1 {
		t.Errorf("expected 1 compile RPC call due to deduplication, got %d", fakeComp.calls())
	}
}

// TestCompilerClient_DeduplicationDistinctKeys verifies that requests with different
// models or artifacts do not share deduplication keys.
func TestCompilerClient_DeduplicationDistinctKeys(t *testing.T) {
	req1 := &pb.CompileRequest{
		Artifact:    "vxpu-artifacts/model:v1",
		Plan:        &planpb.PlanFile{},
		MachineKind: "mk1",
		Packages: []*planpb.Package{
			{Name: "s0", Key: "k0"},
		},
	}
	req2 := &pb.CompileRequest{
		Artifact:    "vxpu-artifacts/model:v2", // different artifact!
		Plan:        &planpb.PlanFile{},
		MachineKind: "mk1",
		Packages: []*planpb.Package{
			{Name: "s0", Key: "k0"},
		},
	}

	key1 := compileDedupKey("modelA", req1)
	key2 := compileDedupKey("modelA", req2)
	if key1 == key2 {
		t.Errorf("expected different dedup keys for different Artifact, got same: %s", key1)
	}

	keyModelA := compileDedupKey("modelA", req1)
	keyModelB := compileDedupKey("modelB", req1) // different model!
	if keyModelA == keyModelB {
		t.Errorf("expected different dedup keys for different model, got same: %s", keyModelA)
	}
}

type mockAgent struct {
	pb.UnimplementedAgentServer
	mu         sync.Mutex
	processes  map[string]*pb.ProcessStatus
	startedIDs []string
	stoppedIDs []string
	startHook  func(id string) (*pb.ProcessStatus, error)
	stopHook   func(id string) error
	getHook    func(id string) (*pb.ProcessStatus, error)
}

func newMockAgent() *mockAgent {
	return &mockAgent{
		processes: make(map[string]*pb.ProcessStatus),
	}
}

func (a *mockAgent) StartProcess(ctx context.Context, in *pb.StartProcessRequest, _ ...grpc.CallOption) (*pb.StartProcessResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.startedIDs = append(a.startedIDs, in.GetId())
	if a.startHook != nil {
		st, err := a.startHook(in.GetId())
		if err != nil {
			return nil, err
		}
		a.processes[in.GetId()] = st
		return &pb.StartProcessResponse{Status: st}, nil
	}
	st := &pb.ProcessStatus{
		Id:       in.GetId(),
		Process:  in.GetProcess(),
		State:    "running",
		Endpoint: "127.0.0.1:50051",
	}
	a.processes[in.GetId()] = st
	return &pb.StartProcessResponse{Status: st}, nil
}

func (a *mockAgent) StopProcess(ctx context.Context, in *pb.StopProcessRequest, _ ...grpc.CallOption) (*pb.StopProcessResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.stoppedIDs = append(a.stoppedIDs, in.GetId())
	if a.stopHook != nil {
		if err := a.stopHook(in.GetId()); err != nil {
			return nil, err
		}
	}
	delete(a.processes, in.GetId())
	return &pb.StopProcessResponse{}, nil
}

func (a *mockAgent) GetProcess(ctx context.Context, in *pb.GetProcessRequest, _ ...grpc.CallOption) (*pb.GetProcessResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.getHook != nil {
		st, err := a.getHook(in.GetId())
		if err != nil {
			return nil, err
		}
		return &pb.GetProcessResponse{Status: st}, nil
	}
	st, ok := a.processes[in.GetId()]
	if !ok {
		return nil, errors.New("not found")
	}
	return &pb.GetProcessResponse{Status: st}, nil
}

func (a *mockAgent) MountWeights(ctx context.Context, in *pb.MountWeightsRequest, opts ...grpc.CallOption) (*pb.MountWeightsResponse, error) {
	return nil, errors.New("unimplemented")
}
func (a *mockAgent) UnmountWeights(ctx context.Context, in *pb.UnmountWeightsRequest, opts ...grpc.CallOption) (*pb.UnmountWeightsResponse, error) {
	return nil, errors.New("unimplemented")
}
func (a *mockAgent) ListProcesses(ctx context.Context, in *pb.ListProcessesRequest, opts ...grpc.CallOption) (*pb.ListProcessesResponse, error) {
	return nil, errors.New("unimplemented")
}
func (a *mockAgent) StageBlobs(ctx context.Context, in *pb.StageBlobsRequest, opts ...grpc.CallOption) (*pb.StageBlobsResponse, error) {
	return nil, errors.New("unimplemented")
}
func (a *mockAgent) ListBlobs(ctx context.Context, in *pb.ListBlobsRequest, opts ...grpc.CallOption) (*pb.ListBlobsResponse, error) {
	return nil, errors.New("unimplemented")
}
func (a *mockAgent) StagePackages(ctx context.Context, in *pb.StagePackagesRequest, opts ...grpc.CallOption) (*pb.StagePackagesResponse, error) {
	return nil, errors.New("unimplemented")
}
func (a *mockAgent) DescribeMachine(ctx context.Context, in *pb.DescribeMachineRequest, opts ...grpc.CallOption) (*pb.Probe, error) {
	return nil, errors.New("unimplemented")
}

type fakeTestCompiler struct {
	pb.UnimplementedCompilerServer
	mu                 sync.Mutex
	compileCalls       int32
	compileBodiesCalls int32
	compileHook        func(req *pb.CompileRequest) (*pb.CompileResponse, error)
	compileBodiesHook  func(req *pb.CompileBodiesRequest) (*pb.CompileBodiesResponse, error)
}

func (s *fakeTestCompiler) calls() int32 {
	return atomic.LoadInt32(&s.compileCalls)
}

func (s *fakeTestCompiler) bodyCalls() int32 {
	return atomic.LoadInt32(&s.compileBodiesCalls)
}

func startFakeCompilerServer(t *testing.T, srv *fakeTestCompiler, opts ...grpc.ServerOption) (string, func()) {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen failed: %v", err)
	}
	s := grpc.NewServer(opts...)
	pb.RegisterCompilerServer(s, srv)
	h := health.NewServer()
	h.SetServingStatus("", grpc_health_v1.HealthCheckResponse_SERVING)
	grpc_health_v1.RegisterHealthServer(s, h)

	go func() {
		_ = s.Serve(lis)
	}()

	cleanup := func() {
		s.Stop()
		_ = lis.Close()
	}
	return lis.Addr().String(), cleanup
}

func TestCompilerClient_MTLS(t *testing.T) {
	pkiDir := t.TempDir()
	if err := pki.EnsureDir(t.Context(), pkiDir, pki.Options{}); err != nil {
		t.Fatalf("pki.EnsureDir: %v", err)
	}
	serverCreds, err := mtls.LoadAgentServerCredentials(t.Context(), filepath.Join(pkiDir, "agent"))
	if err != nil {
		t.Fatalf("LoadAgentServerCredentials: %v", err)
	}
	coordCreds, err := mtls.LoadCoordinatorClientCredentials(t.Context(), filepath.Join(pkiDir, "coordinator"))
	if err != nil {
		t.Fatalf("LoadCoordinatorClientCredentials: %v", err)
	}

	fakeComp := &fakeTestCompiler{}
	endpoint, cleanup := startFakeCompilerServer(t, fakeComp, grpc.Creds(serverCreds))
	defer cleanup()

	agentMock := newMockAgent()
	agentMock.startHook = func(id string) (*pb.ProcessStatus, error) {
		return &pb.ProcessStatus{
			Id:       id,
			Process:  "compiler",
			State:    "running",
			Endpoint: endpoint,
		}, nil
	}

	req := &pb.CompileRequest{
		Artifact:        "vxpu-artifacts/test-model:v1",
		Plan:            &planpb.PlanFile{},
		MachineKind:     "cpu:test",
		SoftwareVersion: "v1",
		Device:          "cpu",
		Packages: []*planpb.Package{
			{Name: "submod_0", Key: "pkg_mtls_key"},
		},
	}

	// Valid coordinator credentials compile successfully.
	client := NewCompilerClient(agentMock, newTestStore())
	client.UseCredentials(coordCreds)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	rep, err := client.Compile(ctx, "test-model", req)
	if err != nil {
		t.Fatalf("Compile over mTLS failed: %v", err)
	}
	if len(rep.GetPresent()) != 1 || rep.GetPresent()[0].GetKey() != "pkg_mtls_key" {
		t.Errorf("unexpected report: %+v", rep)
	}

	// Plaintext CompilerClient fails against the mTLS compiler.
	plainClient := NewCompilerClient(agentMock, newTestStore())
	plainCtx, plainCancel := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer plainCancel()
	if _, err := plainClient.Compile(plainCtx, "test-model", req); err == nil {
		t.Fatalf("expected plaintext CompilerClient to fail against mTLS compiler")
	}

	// Wrong-CA coordinator credentials fail against the mTLS compiler.
	otherPKIDir := t.TempDir()
	if err := pki.EnsureDir(t.Context(), otherPKIDir, pki.Options{}); err != nil {
		t.Fatalf("pki.EnsureDir(other): %v", err)
	}
	wrongCreds, err := mtls.LoadCoordinatorClientCredentials(t.Context(), filepath.Join(otherPKIDir, "coordinator"))
	if err != nil {
		t.Fatalf("LoadCoordinatorClientCredentials(other): %v", err)
	}
	wrongClient := NewCompilerClient(agentMock, newTestStore())
	wrongClient.UseCredentials(wrongCreds)
	wrongCtx, wrongCancel := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer wrongCancel()
	if _, err := wrongClient.Compile(wrongCtx, "test-model", req); err == nil {
		t.Fatalf("expected wrong-CA CompilerClient to fail against mTLS compiler")
	}
}

func (s *fakeTestCompiler) Compile(ctx context.Context, req *pb.CompileRequest) (*pb.CompileResponse, error) {
	atomic.AddInt32(&s.compileCalls, 1)
	s.mu.Lock()
	hook := s.compileHook
	s.mu.Unlock()

	if hook != nil {
		return hook(req)
	}

	present := make([]*planpb.Package, len(req.GetPackages()))
	for i, p := range req.GetPackages() {
		present[i] = &planpb.Package{
			Name: p.GetName(),
			Key:  p.GetKey(),
		}
	}
	return &pb.CompileResponse{
		Report: &planpb.PackageReport{
			Present:     present,
			MachineKind: req.GetMachineKind(),
		},
	}, nil
}

func (s *fakeTestCompiler) CompileBodies(ctx context.Context, req *pb.CompileBodiesRequest) (*pb.CompileBodiesResponse, error) {
	atomic.AddInt32(&s.compileBodiesCalls, 1)
	s.mu.Lock()
	hook := s.compileBodiesHook
	s.mu.Unlock()

	if hook != nil {
		return hook(req)
	}
	outcomes := make([]*planpb.BodyCompileOutcome, len(req.GetTargets()))
	for i, target := range req.GetTargets() {
		outcomes[i] = &planpb.BodyCompileOutcome{
			Op:              target.GetOp(),
			Body:            target.GetBody(),
			MachineKind:     req.GetMachineKind(),
			SoftwareVersion: req.GetSoftwareVersion(),
			Compiled:        true,
		}
	}
	return &pb.CompileBodiesResponse{Outcomes: outcomes}, nil
}

func TestCompilerClient_IsolatesDistinctBodiesAndReplans(t *testing.T) {
	const (
		machineKind = "gpu:nvidia l4"
		swVersion   = "v-iso-1"
		failReason  = "ptxas: fp8 instruction unsupported"
	)

	var seenTargets []*pb.BodyCompileTarget
	fakeComp := &fakeTestCompiler{
		compileHook: func(req *pb.CompileRequest) (*pb.CompileResponse, error) {
			var failed []*planpb.CompileFailure
			for _, pkg := range req.GetPackages() {
				failed = append(failed, &planpb.CompileFailure{
					Package:         pkg,
					MachineKind:     req.GetMachineKind(),
					SoftwareVersion: req.GetSoftwareVersion(),
					Reason:          failReason,
				})
			}
			return &pb.CompileResponse{
				Report: &planpb.PackageReport{
					Failed:      failed,
					MachineKind: req.GetMachineKind(),
				},
			}, nil
		},
		compileBodiesHook: func(req *pb.CompileBodiesRequest) (*pb.CompileBodiesResponse, error) {
			seenTargets = append(seenTargets, req.GetTargets()...)
			outcomes := make([]*planpb.BodyCompileOutcome, len(req.GetTargets()))
			for i, target := range req.GetTargets() {
				if target.GetOp() == "vxpu::fp8_linear" && target.GetBody() == "gpu-fp8-gemv" {
					outcomes[i] = &planpb.BodyCompileOutcome{
						Op:              target.GetOp(),
						Body:            target.GetBody(),
						MachineKind:     req.GetMachineKind(),
						SoftwareVersion: req.GetSoftwareVersion(),
						Compiled:        false,
						Reason:          failReason,
					}
					continue
				}
				outcomes[i] = &planpb.BodyCompileOutcome{
					Op:              target.GetOp(),
					Body:            target.GetBody(),
					MachineKind:     req.GetMachineKind(),
					SoftwareVersion: req.GetSoftwareVersion(),
					Compiled:        true,
				}
			}
			return &pb.CompileBodiesResponse{Outcomes: outcomes}, nil
		},
	}

	endpoint, cleanup := startFakeCompilerServer(t, fakeComp)
	defer cleanup()

	agentMock := newMockAgent()
	agentMock.startHook = func(id string) (*pb.ProcessStatus, error) {
		return &pb.ProcessStatus{Id: id, Process: "compiler", State: "running", Endpoint: endpoint}, nil
	}

	// Segment submod_0 has 4 call sites sharing 2 distinct (op, body) pairs.
	plan := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name: ProgramNameDecode,
			Sites: []*planpb.PlanSite{
				{Id: "fp8_linear_0", Body: "gpu-fp8-gemv"},
				{Id: "fp8_linear_1", Body: "gpu-fp8-gemv"},
				{Id: "rotary_0", Body: "gpu-triton"},
				{Id: "rotary_1", Body: "gpu-triton"},
			},
			Segments: []*planpb.Segment{
				{
					Name: "submod_0",
					CallSites: []*planpb.CallSite{
						{Node: "fp8_linear_0", Op: "vxpu::fp8_linear"},
						{Node: "fp8_linear_1", Op: "vxpu::fp8_linear"},
						{Node: "rotary_0", Op: "vxpu::rotary"},
						{Node: "rotary_1", Op: "vxpu::rotary"},
					},
				},
				{
					Name: "submod_1",
					CallSites: []*planpb.CallSite{
						{Node: "fp8_linear_0", Op: "vxpu::fp8_linear"},
						{Node: "rotary_0", Op: "vxpu::rotary"},
					},
				},
			},
		}},
	}

	store := newTestStore()
	client := NewCompilerClient(agentMock, store)

	rep, err := client.Compile(t.Context(), "test-model", &pb.CompileRequest{
		Artifact:        "vxpu-artifacts/test-model:v1",
		Plan:            plan,
		MachineKind:     machineKind,
		SoftwareVersion: swVersion,
		Device:          "cuda",
		Packages:        []*planpb.Package{{Name: "submod_0", Key: "pkg_0"}},
	})
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if got := fakeComp.bodyCalls(); got != 1 {
		t.Fatalf("CompileBodies calls = %d, want 1", got)
	}
	if len(seenTargets) != 2 {
		t.Fatalf("isolated targets = %d, want 2 distinct (op, body) pairs: %+v", len(seenTargets), seenTargets)
	}
	if seenTargets[0].GetOp() != "vxpu::fp8_linear" || seenTargets[0].GetNode() != "fp8_linear_0" {
		t.Errorf("first target = %+v, want vxpu::fp8_linear at fp8_linear_0", seenTargets[0])
	}
	if seenTargets[1].GetOp() != "vxpu::rotary" || seenTargets[1].GetNode() != "rotary_0" {
		t.Errorf("second target = %+v, want vxpu::rotary at rotary_0", seenTargets[1])
	}
	if len(rep.GetBodyOutcomes()) != 2 {
		t.Fatalf("report.BodyOutcomes = %d, want 2", len(rep.GetBodyOutcomes()))
	}

	// Second failure referencing the same already-recorded bodies must cost 0 new builds.
	_, err = client.Compile(t.Context(), "test-model", &pb.CompileRequest{
		Artifact:        "vxpu-artifacts/test-model:v1",
		Plan:            plan,
		MachineKind:     machineKind,
		SoftwareVersion: swVersion,
		Device:          "cuda",
		Packages:        []*planpb.Package{{Name: "submod_1", Key: "pkg_1"}},
	})
	if err != nil {
		t.Fatalf("second Compile: %v", err)
	}
	if got := fakeComp.bodyCalls(); got != 1 {
		t.Fatalf("CompileBodies calls after second failure = %d, want 1 (no redundant builds)", got)
	}

	// Replanning with the same store avoids gpu-fp8-gemv and picks the catalog's next body.
	cat, err := DefaultKernelCatalog()
	if err != nil {
		t.Fatalf("DefaultKernelCatalog: %v", err)
	}
	sites := []*planpb.CallSite{
		{Node: "fp8_linear_0", Op: "vxpu::fp8_linear", Rows: 1, Dtype: "bfloat16"},
		{Node: "rotary_0", Op: "vxpu::rotary", Rows: 1, Dtype: "bfloat16"},
	}
	planned, err := PlanSites(t.Context(), sites, cat, nil, "cuda", PlanOptions{
		Store:           store,
		MachineKind:     machineKind,
		SoftwareVersion: swVersion,
	})
	if err != nil {
		t.Fatalf("PlanSites: %v", err)
	}
	if planned[0].GetBody() != "gpu-bf16-copy" {
		t.Errorf("replanned fp8_linear body = %q, want %q", planned[0].GetBody(), "gpu-bf16-copy")
	}
	if !strings.Contains(planned[0].GetBodyReason(), failReason) {
		t.Errorf("replanned fp8_linear body_reason = %q, want substring %q", planned[0].GetBodyReason(), failReason)
	}
	if planned[1].GetBody() != "gpu-triton" {
		t.Errorf("replanned rotary body = %q, want %q", planned[1].GetBody(), "gpu-triton")
	}
}

func TestCompilerClient_CombinationFailureBlamesNoBody(t *testing.T) {
	const (
		machineKind = "cpu:test:avx512"
		swVersion   = "v-combo-1"
		comboReason = "combination error: Float8_e8m0fnu"
	)

	fakeComp := &fakeTestCompiler{
		compileHook: func(req *pb.CompileRequest) (*pb.CompileResponse, error) {
			return &pb.CompileResponse{
				Report: &planpb.PackageReport{
					Failed: []*planpb.CompileFailure{{
						Package:         req.GetPackages()[0],
						MachineKind:     req.GetMachineKind(),
						SoftwareVersion: req.GetSoftwareVersion(),
						Reason:          comboReason,
					}},
					MachineKind: req.GetMachineKind(),
				},
			}, nil
		},
	}

	endpoint, cleanup := startFakeCompilerServer(t, fakeComp)
	defer cleanup()

	agentMock := newMockAgent()
	agentMock.startHook = func(id string) (*pb.ProcessStatus, error) {
		return &pb.ProcessStatus{Id: id, Process: "compiler", State: "running", Endpoint: endpoint}, nil
	}

	plan := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name: ProgramNameDecode,
			Sites: []*planpb.PlanSite{
				{Id: "fp8_linear_0", Body: "reference"},
				{Id: "hc_sinkhorn_0", Body: "reference"},
			},
			Segments: []*planpb.Segment{{
				Name: "submod_6",
				CallSites: []*planpb.CallSite{
					{Node: "fp8_linear_0", Op: "vxpu::fp8_linear"},
					{Node: "hc_sinkhorn_0", Op: "vxpu::hc_sinkhorn"},
				},
			}},
		}},
	}

	store := newTestStore()
	client := NewCompilerClient(agentMock, store)
	_, err := client.Compile(t.Context(), "test-model", &pb.CompileRequest{
		Artifact:        "vxpu-artifacts/test-model:v1",
		Plan:            plan,
		MachineKind:     machineKind,
		SoftwareVersion: swVersion,
		Device:          "cpu",
		Packages:        []*planpb.Package{{Name: "submod_6", Key: "pkg_6"}},
	})
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}

	// Both bodies compiled alone; neither is blamed.
	for _, pair := range [][2]string{{"vxpu::fp8_linear", "reference"}, {"vxpu::hc_sinkhorn", "reference"}} {
		outcome, err := store.GetBodyCompileOutcome(t.Context(), pair[0], pair[1], machineKind, swVersion)
		if err != nil || outcome == nil || !outcome.GetCompiled() {
			t.Errorf("body %s/%s outcome = (%+v, %v), want compiled=true", pair[0], pair[1], outcome, err)
		}
	}
	// Package failure stays recorded.
	pkgFail, err := store.GetCompileFailure(t.Context(), "test-model", "pkg_6")
	if err != nil || pkgFail == nil || pkgFail.GetReason() != comboReason {
		t.Errorf("package failure = (%+v, %v), want reason %q", pkgFail, err, comboReason)
	}
}
