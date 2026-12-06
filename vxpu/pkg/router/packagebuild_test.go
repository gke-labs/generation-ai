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
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/health"
	"google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/fake"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

// dynamicPackageAgent is a fake Agent server whose StagePackages succeeds only
// for keys recorded in present. Missing keys return the exact FailedPrecondition
// format that vxpu-agent emits.
type dynamicPackageAgent struct {
	pb.UnimplementedAgentServer
	mu              sync.Mutex
	endpoint        string
	compilerAddr    string
	softwareVersion string
	present         map[string]bool
	store           *weightstore.Client
	stageCalls      []*pb.StagePackagesRequest
	startCalls      []*pb.StartProcessRequest
	stopCalls       []*pb.StopProcessRequest
	procs           map[string]*pb.ProcessStatus
}

func (a *dynamicPackageAgent) DescribeMachine(_ context.Context, _ *pb.DescribeMachineRequest) (*pb.Probe, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return &pb.Probe{SoftwareVersion: a.softwareVersion}, nil
}

func (a *dynamicPackageAgent) StartProcess(_ context.Context, req *pb.StartProcessRequest) (*pb.StartProcessResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.startCalls = append(a.startCalls, req)
	if a.procs == nil {
		a.procs = make(map[string]*pb.ProcessStatus)
	}
	ep := a.endpoint
	if req.GetProcess() == "compiler" {
		ep = a.compilerAddr
	}
	st := &pb.ProcessStatus{
		Id:       req.GetId(),
		Process:  req.GetProcess(),
		State:    "running",
		Pid:      1234,
		Endpoint: ep,
	}
	a.procs[req.GetId()] = st
	return &pb.StartProcessResponse{Status: st}, nil
}

func (a *dynamicPackageAgent) StopProcess(_ context.Context, req *pb.StopProcessRequest) (*pb.StopProcessResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.stopCalls = append(a.stopCalls, req)
	if st, ok := a.procs[req.GetId()]; ok {
		st.State = "exited"
	}
	return &pb.StopProcessResponse{}, nil
}

func (a *dynamicPackageAgent) GetProcess(_ context.Context, req *pb.GetProcessRequest) (*pb.GetProcessResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if st, ok := a.procs[req.GetId()]; ok {
		return &pb.GetProcessResponse{Status: st}, nil
	}
	if req.GetId() == "executor" {
		return &pb.GetProcessResponse{
			Status: &pb.ProcessStatus{
				Id:       "executor",
				Process:  "executor",
				State:    "running",
				Pid:      1234,
				Endpoint: a.endpoint,
			},
		}, nil
	}
	return nil, status.Errorf(codes.NotFound, "process %q not found", req.GetId())
}

func (a *dynamicPackageAgent) StagePackages(ctx context.Context, req *pb.StagePackagesRequest) (*pb.StagePackagesResponse, error) {
	a.mu.Lock()
	a.stageCalls = append(a.stageCalls, req)
	store := a.store
	present := a.present
	a.mu.Unlock()

	var missing []string
	for _, key := range req.GetKeys() {
		if store != nil {
			has, err := store.HasPackage(ctx, req.GetModel(), key)
			if err != nil {
				return nil, status.Errorf(codes.Unavailable, "checking package %s: %v", key, err)
			}
			if !has {
				missing = append(missing, key)
			}
			continue
		}
		a.mu.Lock()
		ok := present[req.GetModel()+"/"+key]
		a.mu.Unlock()
		if !ok {
			missing = append(missing, key)
		}
	}
	if len(missing) > 0 {
		repo := weightstore.PackageRepository(req.GetModel())
		return nil, status.Errorf(
			codes.FailedPrecondition,
			"missing package(s) [%s]: not in local cache /mnt/ssd/packages or modelstore http://store (%s); build the plan's packages",
			strings.Join(missing, ", "), repo,
		)
	}
	return &pb.StagePackagesResponse{PackageDir: "/mnt/ssd/packages"}, nil
}

func (a *dynamicPackageAgent) markPresent(model string, pkgs []*planpb.Package) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.present == nil {
		a.present = make(map[string]bool)
	}
	for _, p := range pkgs {
		a.present[model+"/"+p.GetKey()] = true
	}
}

func createRunningPod(t *testing.T, cs kubernetes.Interface, namespace, name, ip string) {
	t.Helper()
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: namespace},
		Status:     corev1.PodStatus{Phase: corev1.PodRunning, PodIP: ip},
	}
	if _, err := cs.CoreV1().Pods(namespace).Create(t.Context(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatalf("creating fake pod %s: %v", name, err)
	}
}

func newPackageBuildTestFixture(t *testing.T, agent *dynamicPackageAgent) (*Server, *ModelReconciler, *reconcilerFakeExecutor) {
	t.Helper()
	execLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen executor: %v", err)
	}
	exec := &reconcilerFakeExecutor{}
	execSrv := grpc.NewServer()
	pb.RegisterExecutorServer(execSrv, exec)
	go func() { _ = execSrv.Serve(execLis) }()
	t.Cleanup(func() {
		execSrv.Stop()
		_ = execLis.Close()
	})
	agent.endpoint = execLis.Addr().String()

	agentLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen agent: %v", err)
	}
	agentSrv := grpc.NewServer()
	pb.RegisterAgentServer(agentSrv, agent)
	go func() { _ = agentSrv.Serve(agentLis) }()
	t.Cleanup(func() {
		agentSrv.Stop()
		_ = agentLis.Close()
	})

	clientset := fake.NewSimpleClientset()
	srv := &Server{
		clientset:        clientset,
		namespace:        "default",
		imageName:        "test-image",
		executorPort:     50051,
		agentPort:        50052,
		peerToModel:      make(map[string]string),
		conns:            make(map[string]*grpc.ClientConn),
		externalModel:    make(map[string]string),
		modelEndpoint:    make(map[string]string),
		loadedTags:       make(map[string]string),
		keyModel:         make(map[string]modelRef),
		registeredModels: make(map[string]modelRef),
		models:           make(map[string]modelState),
		executors:        make(map[string]executorInfo),
		pkgFlights:       make(map[string]*pkgBuildFlight),
		agentDialer: func(string) (*grpc.ClientConn, error) {
			return dialExecutor(agentLis.Addr().String(), nil)
		},
	}
	t.Cleanup(func() { _ = srv.Close() })

	rec := NewModelReconciler(srv, WithPollInterval(10*time.Millisecond), WithResyncPeriod(time.Hour))
	srv.reconciler = rec
	return srv, rec, exec
}

func TestPackageBuild_MissingPackagesBuildsAndTransitionsToReady(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	keyA := strings.Repeat("a", 32)
	keyB := strings.Repeat("b", 32)
	planWithPkgs := &planpb.PlanFile{
		TreeCommit: "deadbeef1234",
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{
				{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_PACKAGE, PackageKey: keyA},
				{Name: "submod_1", Run: planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH},
				{Name: "submod_2", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: keyB},
			},
		}},
	}

	agent := &dynamicPackageAgent{softwareVersion: "deadbeef1234"}
	srv, rec, exec := newPackageBuildTestFixture(t, agent)

	buildStarted := make(chan PackageBuildRequest, 1)
	releaseBuild := make(chan struct{})
	var buildCalls atomic.Int32
	srv.UsePackageBuilder(func(ctx context.Context, req PackageBuildRequest) error {
		buildCalls.Add(1)
		buildStarted <- req
		select {
		case <-releaseBuild:
		case <-ctx.Done():
			return ctx.Err()
		}
		agent.markPresent(req.Model, req.Packages)
		return nil
	})

	rec.Start(ctx)
	defer rec.Stop()

	manifest := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/auto-build"},"files":{}}`
	key := artifactKey(manifest)
	createRunningPod(t, srv.clientset, "default", "vxpu-executor-"+key, "10.0.0.1")

	gen := rec.SetDesired(InstanceDesired{
		Key:      key,
		Model:    "org/auto-build",
		Artifact: "vxpu-artifacts/org/auto-build:tag1",
		Request: &pb.LoadModelRequest{
			ManifestJson: manifest,
			PlanFile:     planWithPkgs,
		},
	})

	type waitResult struct {
		st  InstanceStatus
		err error
	}
	waitCh := make(chan waitResult, 1)
	go func() {
		st, err := rec.Wait(ctx, key, gen)
		waitCh <- waitResult{st: st, err: err}
	}()

	var gotReq PackageBuildRequest
	select {
	case gotReq = <-buildStarted:
	case <-ctx.Done():
		t.Fatal("timed out waiting for package build to start")
	}

	// While compiling, the instance stays in retryable Loading phase and Wait does not fail.
	if st := rec.Status(key); st.Phase != InstancePhaseLoading {
		t.Fatalf("status phase during package build = %v, want %v", st.Phase, InstancePhaseLoading)
	}
	select {
	case res := <-waitCh:
		t.Fatalf("Wait returned early during package build: st=%+v err=%v", res.st, res.err)
	case <-time.After(35 * time.Millisecond):
	}
	exec.mu.Lock()
	loadsDuringBuild := exec.loads
	exec.mu.Unlock()
	if loadsDuringBuild != 0 {
		t.Fatalf("LoadModel calls during build = %d, want 0", loadsDuringBuild)
	}

	if gotReq.Model != "org/auto-build" {
		t.Errorf("buildReq.Model = %q, want %q", gotReq.Model, "org/auto-build")
	}
	if gotReq.Artifact != "vxpu-artifacts/org/auto-build:tag1" {
		t.Errorf("buildReq.Artifact = %q, want %q", gotReq.Artifact, "vxpu-artifacts/org/auto-build:tag1")
	}
	if gotReq.Program != kernelplan.ProgramNameDecode {
		t.Errorf("buildReq.Program = %q, want %q", gotReq.Program, kernelplan.ProgramNameDecode)
	}
	if gotReq.SoftwareVersion != "deadbeef1234" {
		t.Errorf("buildReq.SoftwareVersion = %q, want %q", gotReq.SoftwareVersion, "deadbeef1234")
	}
	if len(gotReq.Packages) != 2 || gotReq.Packages[0].GetKey() != keyA || gotReq.Packages[1].GetKey() != keyB {
		t.Errorf("buildReq.Packages = %v, want [%s, %s]", gotReq.Packages, keyA, keyB)
	}

	close(releaseBuild)

	res := <-waitCh
	if res.err != nil {
		t.Fatalf("Wait: %v", res.err)
	}
	if res.st.Phase != InstancePhasePassed {
		t.Fatalf("final phase = %v, want %v (lastErr=%v)", res.st.Phase, InstancePhasePassed, res.st.LastError)
	}
	if got := buildCalls.Load(); got != 1 {
		t.Errorf("package builder calls = %d, want 1", got)
	}
	agent.mu.Lock()
	stageCalls := len(agent.stageCalls)
	agent.mu.Unlock()
	if stageCalls != 2 {
		t.Errorf("StagePackages calls = %d, want 2 (initial miss + retry after build)", stageCalls)
	}
	exec.mu.Lock()
	loads := exec.loads
	exec.mu.Unlock()
	if loads != 1 {
		t.Errorf("LoadModel calls = %d, want 1", loads)
	}
}

func TestPackageBuild_ConcurrentLoadsDeduplicateSameKey(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	keyShared := strings.Repeat("1", 32)
	keyExtra := strings.Repeat("2", 32)

	agent := &dynamicPackageAgent{softwareVersion: "abc123"}
	srv, rec, _ := newPackageBuildTestFixture(t, agent)

	var mu sync.Mutex
	builtCount := make(map[string]int)
	sharedStarted := make(chan struct{})
	var startedOnce sync.Once
	releaseBuild := make(chan struct{})

	srv.UsePackageBuilder(func(ctx context.Context, req PackageBuildRequest) error {
		hasShared := false
		mu.Lock()
		for _, p := range req.Packages {
			builtCount[req.Model+"/"+p.GetKey()]++
			if p.GetKey() == keyShared {
				hasShared = true
			}
		}
		mu.Unlock()
		if hasShared {
			startedOnce.Do(func() { close(sharedStarted) })
			select {
			case <-releaseBuild:
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		agent.markPresent(req.Model, req.Packages)
		return nil
	})

	rec.Start(ctx)
	defer rec.Stop()

	manifestA := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/shared"},"files":{"a":{"size":1}}}`
	manifestB := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/shared"},"files":{"b":{"size":2}}}`
	manifestC := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/shared"},"files":{"c":{"size":3}}}`
	instKeyA := artifactKey(manifestA)
	instKeyB := artifactKey(manifestB)
	instKeyC := artifactKey(manifestC)
	createRunningPod(t, srv.clientset, "default", "vxpu-executor-"+instKeyA, "10.0.0.11")
	createRunningPod(t, srv.clientset, "default", "vxpu-executor-"+instKeyB, "10.0.0.12")
	createRunningPod(t, srv.clientset, "default", "vxpu-executor-"+instKeyC, "10.0.0.13")

	planSharedOnly := &planpb.PlanFile{
		TreeCommit: "abc123",
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{
				{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: keyShared},
			},
		}},
	}
	planOverlap := &planpb.PlanFile{
		TreeCommit: "abc123",
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{
				{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: keyShared},
				{Name: "submod_1", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: keyExtra},
			},
		}},
	}

	genA := rec.SetDesired(InstanceDesired{
		Key:     instKeyA,
		Model:   "org/shared",
		Request: &pb.LoadModelRequest{ManifestJson: manifestA, PlanFile: planSharedOnly},
	})
	select {
	case <-sharedStarted:
	case <-ctx.Done():
		t.Fatal("timed out waiting for first build of shared key to start")
	}

	// Enqueue B (same keyShared) and C (overlapping [keyShared, keyExtra]) while A's build is in flight.
	genB := rec.SetDesired(InstanceDesired{
		Key:     instKeyB,
		Model:   "org/shared",
		Request: &pb.LoadModelRequest{ManifestJson: manifestB, PlanFile: planSharedOnly},
	})
	genC := rec.SetDesired(InstanceDesired{
		Key:     instKeyC,
		Model:   "org/shared",
		Request: &pb.LoadModelRequest{ManifestJson: manifestC, PlanFile: planOverlap},
	})

	// Wait until B and C have both entered Loading (and C has built keyExtra while waiting on keyShared).
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		extraBuilt := builtCount["org/shared/"+keyExtra]
		mu.Unlock()
		if rec.Status(instKeyB).Phase == InstancePhaseLoading &&
			rec.Status(instKeyC).Phase == InstancePhaseLoading &&
			extraBuilt == 1 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	close(releaseBuild)

	for _, tc := range []struct {
		name string
		key  string
		gen  int64
	}{
		{"A", instKeyA, genA},
		{"B", instKeyB, genB},
		{"C", instKeyC, genC},
	} {
		st, err := rec.Wait(ctx, tc.key, tc.gen)
		if err != nil {
			t.Fatalf("Wait(%s): %v", tc.name, err)
		}
		if st.Phase != InstancePhasePassed {
			t.Fatalf("instance %s phase = %v, want %v (lastErr=%v)", tc.name, st.Phase, InstancePhasePassed, st.LastError)
		}
	}

	mu.Lock()
	sharedBuilds := builtCount["org/shared/"+keyShared]
	extraBuilds := builtCount["org/shared/"+keyExtra]
	mu.Unlock()
	if sharedBuilds != 1 {
		t.Errorf("builds for shared key = %d, want 1 (deduplicated across A, B, and C)", sharedBuilds)
	}
	if extraBuilds != 1 {
		t.Errorf("builds for extra key = %d, want 1", extraBuilds)
	}
}

func TestPackageBuild_FailurePropagationDoesNotLoop(t *testing.T) {
	keyA := strings.Repeat("c", 32)
	planWithPkg := &planpb.PlanFile{
		TreeCommit: "deadbeef",
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{
				{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_PACKAGE, PackageKey: keyA},
			},
		}},
	}
	manifest := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/fail-model"},"files":{}}`
	instKey := artifactKey(manifest)

	t.Run("deterministic_compile_failure_refuses", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		agent := &dynamicPackageAgent{softwareVersion: "deadbeef"}
		srv, rec, exec := newPackageBuildTestFixture(t, agent)

		var calls atomic.Int32
		srv.UsePackageBuilder(func(_ context.Context, _ PackageBuildRequest) error {
			calls.Add(1)
			return status.Error(codes.FailedPrecondition, "compiling packages failed: inductor codegen error")
		})

		rec.Start(ctx)
		defer rec.Stop()
		createRunningPod(t, srv.clientset, "default", "vxpu-executor-"+instKey, "10.0.0.21")

		gen := rec.SetDesired(InstanceDesired{
			Key:     instKey,
			Model:   "org/fail-model",
			Request: &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: planWithPkg},
		})
		st, err := rec.Wait(ctx, instKey, gen)
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if st.Phase != InstancePhaseRefused {
			t.Fatalf("phase = %v, want %v", st.Phase, InstancePhaseRefused)
		}
		if st.LastError == nil || !strings.Contains(st.LastError.Error(), "inductor codegen error") {
			t.Errorf("LastError = %v, want inductor codegen error", st.LastError)
		}

		// Confirm the reconciler stops retrying instead of looping forever.
		time.Sleep(80 * time.Millisecond)
		if got := calls.Load(); got != 1 {
			t.Errorf("builder calls after refusal = %d, want 1", got)
		}
		exec.mu.Lock()
		loads := exec.loads
		exec.mu.Unlock()
		if loads != 0 {
			t.Errorf("LoadModel calls = %d, want 0", loads)
		}
	})

	t.Run("still_missing_after_build_refuses", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		agent := &dynamicPackageAgent{softwareVersion: "deadbeef"}
		srv, rec, _ := newPackageBuildTestFixture(t, agent)

		var calls atomic.Int32
		srv.UsePackageBuilder(func(_ context.Context, _ PackageBuildRequest) error {
			calls.Add(1)
			// Return nil without making the package present.
			return nil
		})

		rec.Start(ctx)
		defer rec.Stop()
		createRunningPod(t, srv.clientset, "default", "vxpu-executor-"+instKey, "10.0.0.22")

		gen := rec.SetDesired(InstanceDesired{
			Key:     instKey,
			Model:   "org/fail-model",
			Request: &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: planWithPkg},
		})
		st, err := rec.Wait(ctx, instKey, gen)
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if st.Phase != InstancePhaseRefused {
			t.Fatalf("phase = %v, want %v", st.Phase, InstancePhaseRefused)
		}
		if st.LastError == nil || !strings.Contains(st.LastError.Error(), "still missing after automatic build") {
			t.Errorf("LastError = %v, want 'still missing after automatic build'", st.LastError)
		}
		time.Sleep(80 * time.Millisecond)
		if got := calls.Load(); got != 1 {
			t.Errorf("builder calls = %d, want 1", got)
		}
	})

	t.Run("transient_builder_error_marks_failed", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		agent := &dynamicPackageAgent{softwareVersion: "deadbeef"}
		srv, rec, _ := newPackageBuildTestFixture(t, agent)

		srv.UsePackageBuilder(func(_ context.Context, _ PackageBuildRequest) error {
			return status.Error(codes.Internal, "compiler process exited unexpectedly")
		})

		rec.Start(ctx)
		defer rec.Stop()
		createRunningPod(t, srv.clientset, "default", "vxpu-executor-"+instKey, "10.0.0.23")

		gen := rec.SetDesired(InstanceDesired{
			Key:     instKey,
			Model:   "org/fail-model",
			Request: &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: planWithPkg},
		})
		st, err := rec.Wait(ctx, instKey, gen)
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if st.Phase != InstancePhaseFailed {
			t.Fatalf("phase = %v, want %v", st.Phase, InstancePhaseFailed)
		}
		if st.LastError == nil || !strings.Contains(st.LastError.Error(), "compiler process exited unexpectedly") {
			t.Errorf("LastError = %v, want compiler process error", st.LastError)
		}
	})
}

// fakeCompilerServer implements pb.CompilerServer and pushes built packages
// into a backing weightstore when failReason is empty.
type fakeCompilerServer struct {
	pb.UnimplementedCompilerServer
	mu         sync.Mutex
	store      *weightstore.Client
	failReason string
	calls      []*pb.CompileRequest
}

func (c *fakeCompilerServer) Compile(ctx context.Context, req *pb.CompileRequest) (*pb.CompileResponse, error) {
	c.mu.Lock()
	c.calls = append(c.calls, req)
	failReason := c.failReason
	store := c.store
	c.mu.Unlock()

	rep := &planpb.PackageReport{
		MachineKind: req.GetMachineKind(),
	}
	if failReason != "" {
		for _, pkg := range req.GetPackages() {
			rep.Failed = append(rep.Failed, &planpb.CompileFailure{
				Package:         pkg,
				MachineKind:     req.GetMachineKind(),
				SoftwareVersion: req.GetSoftwareVersion(),
				Reason:          failReason,
			})
		}
		return &pb.CompileResponse{Report: rep}, nil
	}

	repo := weightstore.PackageRepository(req.GetModel())
	for _, pkg := range req.GetPackages() {
		payload := []byte("compiled-pt2-" + pkg.GetKey())
		digest, err := store.PutBlob(ctx, repo, payload)
		if err != nil {
			return nil, status.Errorf(codes.Internal, "putting package blob: %v", err)
		}
		manifest := &weightstore.Manifest{
			SchemaVersion: 2,
			MediaType:     ociManifestMediaType,
			ArtifactType:  "application/vnd.gke-labs.vxpu.package.v1",
			Config:        weightstore.EmptyConfig,
			Layers: []weightstore.Layer{{
				MediaType:   weightstore.MediaTypeFile,
				Digest:      digest,
				Size:        int64(len(payload)),
				Annotations: map[string]string{"org.opencontainers.image.title": pkg.GetKey() + ".pt2"},
			}},
		}
		if err := store.PutManifest(ctx, repo, pkg.GetKey(), manifest); err != nil {
			return nil, status.Errorf(codes.Internal, "putting package manifest: %v", err)
		}
		rep.Present = append(rep.Present, pkg)
	}
	return &pb.CompileResponse{Report: rep}, nil
}

func (c *fakeCompilerServer) CompileBodies(_ context.Context, req *pb.CompileBodiesRequest) (*pb.CompileBodiesResponse, error) {
	var outcomes []*planpb.BodyCompileOutcome
	for _, target := range req.GetTargets() {
		outcomes = append(outcomes, &planpb.BodyCompileOutcome{
			Op:              target.GetOp(),
			Body:            target.GetBody(),
			MachineKind:     req.GetMachineKind(),
			SoftwareVersion: req.GetSoftwareVersion(),
			Compiled:        false,
			Reason:          c.failReason,
		})
	}
	return &pb.CompileBodiesResponse{Outcomes: outcomes}, nil
}

func startFakeCompilerGRPC(t *testing.T, srv *fakeCompilerServer) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen compiler: %v", err)
	}
	gs := grpc.NewServer()
	pb.RegisterCompilerServer(gs, srv)
	hs := health.NewServer()
	hs.SetServingStatus("", grpc_health_v1.HealthCheckResponse_SERVING)
	grpc_health_v1.RegisterHealthServer(gs, hs)
	go func() { _ = gs.Serve(lis) }()
	t.Cleanup(func() {
		gs.Stop()
		_ = lis.Close()
	})
	return lis.Addr().String()
}

// packageStoreHandler wraps fakeModelstore with OCI registry routes for
// vxpu-packages/, vxpu-failures/, and vxpu-body-outcomes/ so the default
// kernelplan.CompilerClient + weightstore.Client path runs end to end.
func newPackageStoreServer(t *testing.T, ms *fakeModelstore) *httptest.Server {
	t.Helper()
	base := ms.handler(t)
	var mu sync.Mutex
	blobs := make(map[string][]byte)
	manifests := make(map[string][]byte)

	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := strings.TrimPrefix(r.URL.Path, "/v2/")
		isPkgRoute := strings.HasPrefix(r.URL.Path, "/v2/") &&
			(strings.HasPrefix(path, "vxpu-packages/") ||
				strings.HasPrefix(path, "vxpu-failures/") ||
				strings.HasPrefix(path, "vxpu-body-outcomes/"))
		if !isPkgRoute {
			base.ServeHTTP(w, r)
			return
		}

		mu.Lock()
		defer mu.Unlock()
		switch {
		case r.Method == http.MethodPost && strings.HasSuffix(path, "/blobs/uploads/"):
			body, _ := io.ReadAll(r.Body)
			blobs[r.URL.Query().Get("digest")] = body
			w.WriteHeader(http.StatusCreated)
		case r.Method == http.MethodGet && strings.Contains(path, "/blobs/"):
			digest := path[strings.LastIndex(path, "/")+1:]
			b, ok := blobs[digest]
			if !ok {
				http.NotFound(w, r)
				return
			}
			_, _ = w.Write(b)
		case strings.Contains(path, "/manifests/"):
			i := strings.Index(path, "/manifests/")
			key := path[:i] + ":" + path[i+len("/manifests/"):]
			switch r.Method {
			case http.MethodPut:
				body, _ := io.ReadAll(r.Body)
				manifests[key] = body
				w.WriteHeader(http.StatusCreated)
			case http.MethodHead:
				if _, ok := manifests[key]; ok {
					w.WriteHeader(http.StatusOK)
				} else {
					http.NotFound(w, r)
				}
			case http.MethodGet:
				if m, ok := manifests[key]; ok {
					_, _ = w.Write(m)
				} else {
					http.NotFound(w, r)
				}
			default:
				http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			}
		case strings.HasSuffix(path, "/tags/list"):
			name := strings.TrimSuffix(path, "/tags/list")
			var tags []string
			for k := range manifests {
				if n, tag, _ := strings.Cut(k, ":"); n == name {
					tags = append(tags, tag)
				}
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"name": name, "tags": tags})
		default:
			http.NotFound(w, r)
		}
	}))
}

func TestPackageBuild_ByNameEndToEndViaAgentCompiler(t *testing.T) {
	const reportedVersion = "0123456789abcdef0123456789abcdef01234567"
	customManifest := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/M","revision":"main","commit_sha":"` + testCommit + `"},"config":{"model_type":"deepseek_v3"},"files":{"abc":{"size":42,"name":"model.safetensors","source":"https://huggingface.co/org/M/resolve/c/model.safetensors"}},"tensors":{}}`
	customBinding := `{"bound":{"model.layers.0.attn.wq_a.weight":{"shape":[16,16],"dtype":"float8_e4m3fn"}}}`
	customOpsNodes := `[
		{
			"name": "fp8_linear_0",
			"target": "torch.ops.vxpu.fp8_linear.default",
			"outputs": [{"as_tensor": {"name": "fp8_linear_0"}}],
			"metadata": {"nn_module_stack": "L__self__,,Decode;L__self__model.layers.0.attn.wq_a,model.layers.0.attn.wq_a,Linear"}
		},
		{
			"name": "fp8_linear_1",
			"target": "torch.ops.vxpu.fp8_linear.default",
			"outputs": [{"as_tensor": {"name": "fp8_linear_1"}}],
			"metadata": {"nn_module_stack": "L__self__,,Decode;L__self__model.layers.0.ffn.shared_experts.w1,model.layers.0.ffn.shared_experts.w1,Linear"}
		}
	]`
	decodeGraph := makePT2DecodeGraph(t, customOpsNodes, "fp8_linear_1")

	setupEnv := func(t *testing.T, failReason string) (*Server, *loadingExecutor, *dynamicPackageAgent, *fakeCompilerServer, *weightstore.Client) {
		t.Helper()
		ms := &fakeModelstore{
			compiled:    true,
			manifest:    customManifest,
			binding:     customBinding,
			decodeGraph: decodeGraph,
		}
		storeSrv := newPackageStoreServer(t, ms)
		t.Cleanup(storeSrv.Close)
		store := weightstore.New(storeSrv.URL)

		comp := &fakeCompilerServer{store: store, failReason: failReason}
		compAddr := startFakeCompilerGRPC(t, comp)

		executor := &loadingExecutor{acceptAnyGraph: true, probe: probeJSONForMachine(t, "g2-standard-48")}
		lis, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("listen executor: %v", err)
		}
		execSrv := grpc.NewServer()
		pb.RegisterExecutorServer(execSrv, executor)
		go func() { _ = execSrv.Serve(lis) }()
		t.Cleanup(func() {
			execSrv.Stop()
			_ = lis.Close()
		})

		s := NewServer(fake.NewSimpleClientset(), "default", "test-image", "nvidia-l4")
		s.reconciler.Stop()
		s.reconciler = NewModelReconciler(s, WithPollInterval(10*time.Millisecond), WithResyncPeriod(time.Hour))
		s.reconciler.Start(t.Context())
		s.executorPort = lis.Addr().(*net.TCPAddr).Port
		s.UseWeightStore(store)
		t.Cleanup(func() { _ = s.Close() })

		agent := &dynamicPackageAgent{
			endpoint:        lis.Addr().String(),
			compilerAddr:    compAddr,
			softwareVersion: reportedVersion,
			store:           store,
		}
		s.agentDialer = fakeAgentDialer(t, agent)

		key := artifactKey(customManifest)
		createRunningPod(t, s.clientset, "default", "vxpu-executor-"+key, "127.0.0.1")
		return s, executor, agent, comp, store
	}

	t.Run("builds_missing_package_and_serves", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()

		s, executor, agent, comp, store := setupEnv(t, "")
		if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
			t.Fatalf("NewSession: %v", err)
		}

		key := artifactKey(customManifest)
		if st := s.ModelStatus(key); st.Phase != InstancePhasePassed {
			t.Fatalf("ModelStatus.Phase = %v, want %v", st.Phase, InstancePhasePassed)
		}
		if executor.loads != 1 {
			t.Errorf("executor.loads = %d, want 1", executor.loads)
		}

		agent.mu.Lock()
		stageCalls := len(agent.stageCalls)
		var compStarts, compStops int
		var compArtRef string
		for _, sc := range agent.startCalls {
			if sc.GetProcess() == "compiler" {
				compStarts++
				compArtRef = sc.GetArtifact()
			}
		}
		compStops = len(agent.stopCalls)
		agent.mu.Unlock()
		if stageCalls != 2 {
			t.Errorf("StagePackages calls = %d, want 2 (miss then hit after automatic build)", stageCalls)
		}
		if compStarts != 1 {
			t.Errorf("compiler StartProcess calls = %d, want 1", compStarts)
		}
		if compStops != 1 {
			t.Errorf("compiler StopProcess calls = %d, want 1", compStops)
		}
		wantArtRef := weightstore.ArtifactRepository("org/M") + ":" + artifactTag(testCommit, "test-image")
		if compArtRef != wantArtRef {
			t.Errorf("compiler artifact ref = %q, want %q", compArtRef, wantArtRef)
		}

		comp.mu.Lock()
		compileCalls := append([]*pb.CompileRequest(nil), comp.calls...)
		comp.mu.Unlock()
		if len(compileCalls) != 1 {
			t.Fatalf("Compiler.Compile calls = %d, want 1", len(compileCalls))
		}
		cr := compileCalls[0]
		if cr.GetModel() != "org/M" || cr.GetMachineKind() != "gpu:nvidia l4" || cr.GetDevice() != "cuda" || cr.GetSoftwareVersion() != reportedVersion {
			t.Errorf("CompileRequest = (model=%q, mk=%q, dev=%q, ver=%q), want (org/M, gpu:nvidia l4, cuda, %s)",
				cr.GetModel(), cr.GetMachineKind(), cr.GetDevice(), cr.GetSoftwareVersion(), reportedVersion)
		}
		if len(cr.GetPackages()) == 0 {
			t.Fatalf("CompileRequest.Packages is empty")
		}
		for _, pkg := range cr.GetPackages() {
			has, err := store.HasPackage(ctx, "org/M", pkg.GetKey())
			if err != nil || !has {
				t.Errorf("HasPackage(%s) = (%v, %v), want (true, nil)", pkg.GetKey(), has, err)
			}
		}
	})

	t.Run("compiler_report_failure_records_and_refuses", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()

		s, executor, _, comp, store := setupEnv(t, "triton fp8 kernel failed")
		_, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
		if status.Code(err) != codes.FailedPrecondition {
			t.Fatalf("NewSession err = %v (code %v), want FailedPrecondition", err, status.Code(err))
		}
		if !strings.Contains(err.Error(), "triton fp8 kernel failed") {
			t.Errorf("error %q does not contain compile failure reason", err.Error())
		}
		key := artifactKey(customManifest)
		if st := s.ModelStatus(key); st.Phase != InstancePhaseRefused {
			t.Fatalf("ModelStatus.Phase = %v, want %v", st.Phase, InstancePhaseRefused)
		}
		if executor.loads != 0 {
			t.Errorf("executor.loads = %d, want 0 after compile failure", executor.loads)
		}

		time.Sleep(80 * time.Millisecond)
		comp.mu.Lock()
		calls := append([]*pb.CompileRequest(nil), comp.calls...)
		comp.mu.Unlock()
		if len(calls) != 1 {
			t.Errorf("Compiler.Compile calls = %d, want 1 (must not loop on compile failure)", len(calls))
		}
		if len(calls) > 0 && len(calls[0].GetPackages()) > 0 {
			pkgKey := calls[0].GetPackages()[0].GetKey()
			recorded, err := store.GetCompileFailure(ctx, "org/M", pkgKey)
			if err != nil || recorded == nil {
				t.Errorf("GetCompileFailure(%s) = (%v, %v), want recorded failure", pkgKey, recorded, err)
			}
		}
	})
}
