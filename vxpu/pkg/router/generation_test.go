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
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

// TestGenerationIsolation_TwoGenerationsCoexist verifies that two vxpu-router
// generations sharing one Kubernetes namespace isolate executor pods, compile
// jobs, package compile jobs, and WorkerSession CRs without adopting,
// clobbering, or deleting each other's resources.
func TestGenerationIsolation_TwoGenerationsCoexist(t *testing.T) {
	ctx := t.Context()
	const ns = "shared-ns"
	const commit = "0123456789abcdef0123456789abcdef01234567"

	storeSrv := newMultiModelArtifactStore()
	storeSrv.addModel("org/M", commit)
	storeHTTP := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPut && strings.Contains(r.URL.Path, "/v2/vxpu-compile-requests/") {
			w.WriteHeader(http.StatusCreated)
			return
		}
		storeSrv.ServeHTTP(w, r)
	}))
	t.Cleanup(storeHTTP.Close)

	clientset := newRunningWorkerPodClientset("10.244.9.10")
	dynClient := newFakeWorkerSessionDynamicClient()

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentSrv := &workerTestAgent{endpoint: workerAddr}

	newGenRouter := func(gen, img string) *Server {
		srv := NewServer(clientset, ns, img, "")
		if err := srv.UseGeneration(gen); err != nil {
			t.Fatalf("UseGeneration(%q): %v", gen, err)
		}
		srv.UseWeightStore(weightstore.New(storeHTTP.URL))
		srv.agentDialer = fakeAgentDialer(t, agentSrv)
		srv.UseWorkerSessionClient(dynClient)
		t.Cleanup(func() { _ = srv.Close() })
		return srv
	}

	r1 := newGenRouter("v1", "gcr.io/test/vxpu-runtime:v1")
	r2 := newGenRouter("v2", "gcr.io/test/vxpu-runtime:v2")

	// 1. Executor pods: both generations start pods for the same model key, and
	// tearing down v1 leaves v2's pod untouched.
	modelKey := "deadbeef0123456789abcdef01234567"
	placement := Placement{WeightBytes: 1024}
	if _, err := r1.getOrStartPod(ctx, modelKey, &placement); err != nil {
		t.Fatalf("r1.getOrStartPod: %v", err)
	}
	if _, err := r2.getOrStartPod(ctx, modelKey, &placement); err != nil {
		t.Fatalf("r2.getOrStartPod: %v", err)
	}
	podV1, err := clientset.CoreV1().Pods(ns).Get(ctx, "vxpu-executor-v1-"+modelKey, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("expected v1 executor pod: %v", err)
	}
	podV2, err := clientset.CoreV1().Pods(ns).Get(ctx, "vxpu-executor-v2-"+modelKey, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("expected v2 executor pod: %v", err)
	}
	if podV1.Labels[labelGeneration] != "v1" || podV2.Labels[labelGeneration] != "v2" {
		t.Fatalf("pod generation labels = (%q, %q), want (v1, v2)", podV1.Labels[labelGeneration], podV2.Labels[labelGeneration])
	}
	if err := r1.reconciler.teardownInstance(ctx, modelKey, &instanceState{}); err != nil {
		t.Fatalf("r1 teardownInstance: %v", err)
	}
	if _, err := clientset.CoreV1().Pods(ns).Get(ctx, podV1.Name, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Fatalf("expected v1 pod deleted after v1 teardown, got err=%v", err)
	}
	if _, err := clientset.CoreV1().Pods(ns).Get(ctx, podV2.Name, metav1.GetOptions{}); err != nil {
		t.Fatalf("expected v2 pod preserved after v1 teardown, got err=%v", err)
	}

	// 2. Compile Jobs: both generations create disjoint labeled Jobs; ListJobs
	// and GetJob never expose another generation's Jobs.
	repo := weightstore.ArtifactRepository("org/M")
	tag1 := artifactTag(commit, r1.runtimeImage())
	tag2 := artifactTag(commit, r2.runtimeImage())
	if inProg, err := r1.ensureCompileJobForRuntime(ctx, "org/M", "main", commit, repo, tag1, r1.runtimeImage()); err != nil || !inProg {
		t.Fatalf("r1 ensureCompileJobForRuntime = (%v, %v), want (true, nil)", inProg, err)
	}
	if inProg, err := r2.ensureCompileJobForRuntime(ctx, "org/M", "main", commit, repo, tag2, r2.runtimeImage()); err != nil || !inProg {
		t.Fatalf("r2 ensureCompileJobForRuntime = (%v, %v), want (true, nil)", inProg, err)
	}
	job1Name := r1.compileJobName(repo, tag1)
	job2Name := r2.compileJobName(repo, tag2)
	if !strings.HasPrefix(job1Name, "vxpu-compile-v1-") || !strings.HasPrefix(job2Name, "vxpu-compile-v2-") {
		t.Fatalf("compile job names = (%q, %q), want generation-prefixed", job1Name, job2Name)
	}
	j1, err := clientset.BatchV1().Jobs(ns).Get(ctx, job1Name, metav1.GetOptions{})
	if err != nil || j1.Labels[labelGeneration] != "v1" || j1.Spec.Template.Labels[labelGeneration] != "v1" {
		t.Fatalf("v1 compile job = (%+v, %v), want generation=v1 on job and pod template", j1, err)
	}
	list1, err := r1.ListJobs(ctx, &pb.ListJobsRequest{})
	if err != nil {
		t.Fatalf("r1.ListJobs: %v", err)
	}
	if len(list1.GetJobs()) != 1 || list1.GetJobs()[0].GetId() != job1Name {
		t.Fatalf("r1.ListJobs = %+v, want only %q", list1.GetJobs(), job1Name)
	}
	if _, err := r1.GetJob(ctx, &pb.GetJobRequest{Id: job2Name}); status.Code(err) != codes.NotFound {
		t.Fatalf("r1.GetJob(v2 job) err = %v, want NotFound", err)
	}

	// 3. Package compile Jobs: distinct names and generation labels.
	pkgReq := &pb.CompileRequest{
		Model:           "org/M",
		Artifact:        repo + ":" + tag1,
		Program:         "decode",
		MachineKind:     "gpu:nvidia l4",
		SoftwareVersion: "tree-1",
		Device:          "cuda",
		Packages:        []*planpb.Package{{Key: "pkg-a"}},
	}
	pkg1 := r1.packageCompileJob(r1.packageCompileJobName(pkgReq, []string{"pkg-a"}, r1.runtimeImage()), pkgReq, "ref-1", Placement{}, r1.runtimeImage())
	pkg2 := r2.packageCompileJob(r2.packageCompileJobName(pkgReq, []string{"pkg-a"}, r2.runtimeImage()), pkgReq, "ref-2", Placement{}, r2.runtimeImage())
	if !strings.HasPrefix(pkg1.Name, "vxpu-pkg-v1-") || !strings.HasPrefix(pkg2.Name, "vxpu-pkg-v2-") {
		t.Fatalf("package job names = (%q, %q), want generation-prefixed", pkg1.Name, pkg2.Name)
	}
	if pkg1.Labels[labelGeneration] != "v1" || pkg2.Labels[labelGeneration] != "v2" {
		t.Fatalf("package job labels = (%q, %q), want (v1, v2)", pkg1.Labels[labelGeneration], pkg2.Labels[labelGeneration])
	}

	// 4. WorkerSession CRs: each generation creates, lists, and prunes only its
	// own WorkerSession CRs and worker pod.
	ws1, err := r1.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("r1.CreateSession: %v", err)
	}
	ws2, err := r2.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("r2.CreateSession: %v", err)
	}
	cr1, err := r1.workerSessionStore.Get(ctx, ws1.GetSessionId())
	if err != nil {
		t.Fatalf("r1 WorkerSession Get: %v", err)
	}
	if cr1.Labels[labelGeneration] != "v1" || cr1.Spec.PodName != "vxpu-executor-v1-worker" {
		t.Fatalf("v1 WorkerSession = (gen=%q, pod=%q), want (v1, vxpu-executor-v1-worker)", cr1.Labels[labelGeneration], cr1.Spec.PodName)
	}
	if _, err := r1.workerSessionStore.Get(ctx, ws2.GetSessionId()); !apierrors.IsNotFound(err) {
		t.Fatalf("r1 WorkerSession Get(v2 session) = %v, want NotFound", err)
	}
	// Delete v2's worker pod: r1's reconciliation must not touch v2's CR, while
	// r2's reconciliation prunes only v2's CR.
	if err := clientset.CoreV1().Pods(ns).Delete(ctx, "vxpu-executor-v2-worker", metav1.DeleteOptions{}); err != nil {
		t.Fatalf("deleting v2 worker pod: %v", err)
	}
	if err := r1.ReloadWorkerSessions(ctx); err != nil {
		t.Fatalf("r1.ReloadWorkerSessions: %v", err)
	}
	if _, err := r2.workerSessionStore.Get(ctx, ws2.GetSessionId()); err != nil {
		t.Fatalf("expected v2 WorkerSession untouched by r1 reconcile, got err=%v", err)
	}
	if err := r2.ReloadWorkerSessions(ctx); err != nil {
		t.Fatalf("r2.ReloadWorkerSessions: %v", err)
	}
	if _, err := r2.workerSessionStore.Get(ctx, ws2.GetSessionId()); !apierrors.IsNotFound(err) {
		t.Fatalf("expected v2 WorkerSession pruned after v2 pod died, got err=%v", err)
	}
	if _, err := r1.workerSessionStore.Get(ctx, ws1.GetSessionId()); err != nil {
		t.Fatalf("expected v1 WorkerSession still intact after r2 prune, got err=%v", err)
	}
}

// blockingChatExecutor extends a minimal fake ExecutorServer so tests can pause
// an ExecuteChat call mid-flight to verify in_flight_inference_requests.
type blockingChatExecutor struct {
	pb.UnimplementedExecutorServer
	mu          sync.Mutex
	loaded      bool
	chatStarted chan struct{}
	releaseChat chan struct{}
}

func (e *blockingChatExecutor) Describe(_ context.Context, _ *pb.DescribeRequest) (*pb.DescribeResponse, error) {
	return &pb.DescribeResponse{HardwareJson: `{"cpu": "fake-cpu", "cpu_threads": 4, "ram_bytes": 1000000000}`}, nil
}

func (e *blockingChatExecutor) LoadModel(_ context.Context, _ *pb.LoadModelRequest) (*pb.LoadModelResponse, error) {
	e.mu.Lock()
	e.loaded = true
	e.mu.Unlock()
	return &pb.LoadModelResponse{Success: true}, nil
}

func (e *blockingChatExecutor) GetLoad(_ context.Context, _ *pb.GetLoadRequest) (*pb.GetLoadResponse, error) {
	e.mu.Lock()
	loaded := e.loaded
	e.mu.Unlock()
	if !loaded {
		return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_NONE}, nil
	}
	return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_READY}, nil
}

func (e *blockingChatExecutor) NewSession(_ context.Context, _ *pb.NewSessionRequest) (*pb.NewSessionResponse, error) {
	return &pb.NewSessionResponse{SessionId: "s-1"}, nil
}

func (e *blockingChatExecutor) ExecuteChat(ctx context.Context, _ *pb.ExecuteChatRequest) (*pb.ExecuteChatResponse, error) {
	select {
	case e.chatStarted <- struct{}{}:
	default:
	}
	select {
	case <-e.releaseChat:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	return &pb.ExecuteChatResponse{Response: &pb.ChatResponse{Text: "ok", Generated: 1}}, nil
}

// TestRouterControl_WarmModelAndGenerationStatus verifies non-blocking
// pre-warming across compile -> load -> ready and checks active model,
// inference session, in-flight request, worker session, and drain-to-zero
// reporting via RouterControl.
func TestRouterControl_WarmModelAndGenerationStatus(t *testing.T) {
	ctx := t.Context()
	const ns = "rollout-ns"
	const runtimeImg = "gcr.io/test/vxpu-runtime:v2"
	const commit = "fedcba9876543210fedcba9876543210fedcba98"
	manifestJSON := testModelManifest("org/warm-model", commit)

	storeSrv := newMultiModelArtifactStore()
	storeSrv.addModel("org/warm-model", commit)
	storeHTTP := httptest.NewServer(storeSrv)
	t.Cleanup(storeHTTP.Close)

	execSrv := &blockingChatExecutor{
		chatStarted: make(chan struct{}, 1),
		releaseChat: make(chan struct{}),
	}
	execLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen executor: %v", err)
	}
	execGRPC := grpc.NewServer()
	pb.RegisterExecutorServer(execGRPC, execSrv)
	go func() { _ = execGRPC.Serve(execLis) }()
	t.Cleanup(execGRPC.Stop)

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	execAgent := &generationTestAgent{
		reconcilerFakeAgent: &reconcilerFakeAgent{endpoint: execLis.Addr().String()},
		workerAddr:          workerAddr,
	}

	clientset := newRunningWorkerPodClientset("10.244.8.20")
	srv := NewServer(clientset, ns, runtimeImg, "")
	t.Cleanup(func() { _ = srv.Close() })
	srv.reconciler.Stop()
	srv.reconciler = NewModelReconciler(srv, WithPollInterval(15*time.Millisecond), WithResyncPeriod(0), WithKeepAlive(0))
	srv.reconciler.Start(ctx)
	if err := srv.UseGeneration("v2"); err != nil {
		t.Fatalf("UseGeneration: %v", err)
	}
	srv.UseWeightStore(weightstore.New(storeHTTP.URL))
	srv.agentDialer = fakeAgentDialer(t, execAgent)

	var clockMu sync.Mutex
	now := time.Date(2026, 12, 14, 12, 0, 0, 0, time.UTC)
	srv.inferenceSessionNow = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return now
	}
	srv.inferenceSessionKeepAlive = 5 * time.Minute

	// 1. Trigger non-blocking WarmModel before the compiled artifact exists.
	warmResp, err := srv.WarmModel(ctx, &pb.WarmModelRequest{Model: "org/warm-model"})
	if err != nil {
		t.Fatalf("WarmModel(uncompiled): %v", err)
	}
	if !warmResp.GetCompiling() || warmResp.GetReady() || warmResp.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_LOADING {
		t.Fatalf("WarmModel(uncompiled) = %+v, want Compiling=true Ready=false Phase=LOADING", warmResp)
	}
	st, err := srv.GetGenerationStatus(ctx, &pb.GetGenerationStatusRequest{})
	if err != nil {
		t.Fatalf("GetGenerationStatus(compiling): %v", err)
	}
	if st.GetGeneration() != "v2" || len(st.GetModels()) != 1 || !st.GetModels()[0].GetCompiling() || st.GetModels()[0].GetReady() {
		t.Fatalf("GetGenerationStatus(compiling) = %+v, want v2 with 1 compiling non-ready model", st)
	}

	// 2. Publish the compiled artifact in modelstore; ModelReconciler must
	// promote the warm placeholder and reach Ready without another WarmModel call.
	storeSrv.addArtifact(t, "org/warm-model", commit, runtimeImg, manifestJSON, []byte("prefill"))
	deadline := time.Now().Add(5 * time.Second)
	var readyModel *pb.GenerationModelStatus
	for time.Now().Before(deadline) {
		st, err = srv.GetGenerationStatus(ctx, &pb.GetGenerationStatusRequest{})
		if err != nil {
			t.Fatalf("GetGenerationStatus(wait ready): %v", err)
		}
		if len(st.GetModels()) == 1 && st.GetModels()[0].GetReady() {
			readyModel = st.GetModels()[0]
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if readyModel == nil {
		t.Fatalf("timed out waiting for warmed model to become ready; last status = %+v", st)
	}
	if readyModel.GetCompiling() || readyModel.GetKey() != artifactKey(manifestJSON) {
		t.Fatalf("readyModel = %+v, want Compiling=false and real artifact key", readyModel)
	}

	// 3. Open an inference session, pause an in-flight Chat turn, and open a
	// TensorWorker session to verify all three drain counters.
	sessResp, err := srv.NewSession(ctx, &pb.NewSessionRequest{Model: "org/warm-model"})
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	chatDone := make(chan error, 1)
	go func() {
		_, chatErr := srv.Chat(ctx, &pb.ChatRequest{SessionId: sessResp.GetSessionId(), Text: "hi"})
		chatDone <- chatErr
	}()
	select {
	case <-execSrv.chatStarted:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for Chat to reach executor")
	}

	wsResp, err := srv.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}

	st, err = srv.GetGenerationStatus(ctx, &pb.GetGenerationStatusRequest{})
	if err != nil {
		t.Fatalf("GetGenerationStatus(active): %v", err)
	}
	if st.GetActiveInferenceSessions() != 1 || st.GetInFlightInferenceRequests() != 1 || st.GetActiveWorkerSessions() != 1 {
		t.Fatalf("active counts = (inf=%d inFlight=%d worker=%d), want (1, 1, 1)",
			st.GetActiveInferenceSessions(), st.GetInFlightInferenceRequests(), st.GetActiveWorkerSessions())
	}
	if st.GetModels()[0].GetActiveInferenceSessions() != 1 || st.GetModels()[0].GetInFlightInferenceRequests() != 1 {
		t.Fatalf("model session counts = %+v, want (1, 1)", st.GetModels()[0])
	}

	// Release Chat turn and close TensorWorker session.
	close(execSrv.releaseChat)
	if err := <-chatDone; err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if _, err := srv.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: wsResp.GetSessionId()}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}
	st, err = srv.GetGenerationStatus(ctx, &pb.GetGenerationStatusRequest{})
	if err != nil {
		t.Fatalf("GetGenerationStatus(after turn): %v", err)
	}
	if st.GetActiveInferenceSessions() != 1 || st.GetInFlightInferenceRequests() != 0 || st.GetActiveWorkerSessions() != 0 {
		t.Fatalf("post-turn counts = (inf=%d inFlight=%d worker=%d), want (1, 0, 0)",
			st.GetActiveInferenceSessions(), st.GetInFlightInferenceRequests(), st.GetActiveWorkerSessions())
	}

	// Advance clock past inference session keep-alive to observe full drain to zero.
	clockMu.Lock()
	now = now.Add(6 * time.Minute)
	clockMu.Unlock()
	st, err = srv.GetGenerationStatus(ctx, &pb.GetGenerationStatusRequest{})
	if err != nil {
		t.Fatalf("GetGenerationStatus(drained): %v", err)
	}
	if st.GetActiveInferenceSessions() != 0 || st.GetInFlightInferenceRequests() != 0 || st.GetActiveWorkerSessions() != 0 {
		t.Fatalf("drained counts = (inf=%d inFlight=%d worker=%d), want (0, 0, 0)",
			st.GetActiveInferenceSessions(), st.GetInFlightInferenceRequests(), st.GetActiveWorkerSessions())
	}
}

type generationTestAgent struct {
	*reconcilerFakeAgent
	workerAddr string
}

func (a *generationTestAgent) StartProcess(ctx context.Context, req *pb.StartProcessRequest) (*pb.StartProcessResponse, error) {
	if req.GetProcess() == "worker" || req.GetId() == "worker" {
		return &pb.StartProcessResponse{
			Status: &pb.ProcessStatus{
				Id:       req.GetId(),
				Process:  req.GetProcess(),
				State:    "running",
				Endpoint: a.workerAddr,
			},
		}, nil
	}
	return a.reconcilerFakeAgent.StartProcess(ctx, req)
}

func (a *generationTestAgent) GetProcess(ctx context.Context, req *pb.GetProcessRequest) (*pb.GetProcessResponse, error) {
	if req.GetId() == "worker" {
		return &pb.GetProcessResponse{
			Status: &pb.ProcessStatus{
				Id:       req.GetId(),
				Process:  req.GetId(),
				State:    "running",
				Endpoint: a.workerAddr,
			},
		}, nil
	}
	return a.reconcilerFakeAgent.GetProcess(ctx, req)
}
