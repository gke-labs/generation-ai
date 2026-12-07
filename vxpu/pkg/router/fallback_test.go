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
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/health"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

// chatGatingExecutor wraps loadingExecutor and optionally pauses ExecuteChat so
// tests can assert that hot-upgrade waits for in-flight turns to finish.
type chatGatingExecutor struct {
	loadingExecutor
	chatMu      sync.Mutex
	chatStarted chan struct{}
	chatGate    chan struct{}
}

func (e *chatGatingExecutor) ExecuteChat(ctx context.Context, req *pb.ExecuteChatRequest) (*pb.ExecuteChatResponse, error) {
	e.chatMu.Lock()
	started := e.chatStarted
	gate := e.chatGate
	e.chatMu.Unlock()
	if started != nil {
		select {
		case <-started:
		default:
			close(started)
		}
	}
	if gate != nil {
		select {
		case <-gate:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	return &pb.ExecuteChatResponse{
		Response: &pb.ChatResponse{
			Text:       "ok",
			Generated:  4,
			MsPerToken: 10,
		},
	}, nil
}

func withTestPeer(ctx context.Context, addr string) context.Context {
	return peer.NewContext(ctx, &peer.Peer{Addr: &net.TCPAddr{IP: net.ParseIP(addr), Port: 12345}})
}

func waitForCondition(t *testing.T, timeout time.Duration, desc string, fn func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if fn() {
			return
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", desc)
}

func TestEagerFallback_ServesImmediatelyAndHotUpgrades(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	ctx = withTestPeer(ctx, "127.0.0.1")

	f := newPkgJobFixture(t, nil, nil, nil, "nvidia-l4", "g2-standard-48")
	manifest := pkgTestManifest("org/m", "fallback-upgrade")
	key := artifactKey(manifest)
	seedRunningExecutorPod(t, f.clientset, f.namespace, key, "nvidia-l4", f.server.imageName, f.wsClient.URL(), manifest)

	k1 := strings.Repeat("a", 32)
	k2 := strings.Repeat("b", 32)
	optimalPlan := testPackagedPlan(k1, k2)
	if err := kernelplan.EnsurePlanIdentity(optimalPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity: %v", err)
	}
	fallbackPlan, err := kernelplan.EagerFallbackPlan(optimalPlan)
	if err != nil {
		t.Fatalf("EagerFallbackPlan: %v", err)
	}

	// Default LoadModel (allow_fallback unset) loads eager fallback immediately
	// while the background compile Job builds the missing packages.
	loadResp, err := f.server.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: manifest,
		PlanFile:     optimalPlan,
	})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	if !loadResp.GetSuccess() || !loadResp.GetServingFallback() {
		t.Fatalf("LoadModelResponse = (success=%v, serving_fallback=%v), want (true, true)", loadResp.GetSuccess(), loadResp.GetServingFallback())
	}

	// Verify the compile Job was created in the background and the executor received
	// the uncompiled eager fallback plan (plain torch, no package keys).
	job := waitForJob(t, ctx, f.clientset, f.namespace)
	f.exec.mu.Lock()
	loadedFallback := proto.Clone(f.exec.lastPlanFile).(*planpb.PlanFile)
	loadsBeforeUpgrade := f.exec.loads
	f.exec.mu.Unlock()
	if loadsBeforeUpgrade != 1 {
		t.Fatalf("executor loads while compiling = %d, want 1", loadsBeforeUpgrade)
	}
	if loadedFallback.GetPlanHash() != fallbackPlan.GetPlanHash() {
		t.Fatalf("executor fallback plan_hash = %q, want %q", loadedFallback.GetPlanHash(), fallbackPlan.GetPlanHash())
	}
	for _, seg := range loadedFallback.GetPrograms()[0].GetSegments() {
		if seg.GetRun() != planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH || seg.GetPackageKey() != "" {
			t.Errorf("fallback segment %q = (%v, %q), want (PLAIN_TORCH, empty)", seg.GetName(), seg.GetRun(), seg.GetPackageKey())
		}
	}

	// Instance status and management UI (both JSON and HTML) surface fallback serving.
	st := f.server.reconciler.Status(key)
	if st.Phase != InstancePhasePassed || !st.ServingFallback || st.TargetPlanHash != optimalPlan.GetPlanHash() {
		t.Fatalf("status while serving fallback = %+v, want Passed with ServingFallback=true TargetPlanHash=%q", st, optimalPlan.GetPlanHash())
	}
	mgmtHandler := f.server.ManagementHandler()
	reqJSON := httptest.NewRequest(http.MethodGet, "/", nil)
	reqJSON.Header.Set("Accept", "application/json")
	recJSON := httptest.NewRecorder()
	mgmtHandler.ServeHTTP(recJSON, reqJSON)
	if recJSON.Code != http.StatusOK {
		t.Fatalf("management JSON status = %d, want 200", recJSON.Code)
	}
	var routerSt pb.RouterStatus
	if err := protojson.Unmarshal(recJSON.Body.Bytes(), &routerSt); err != nil {
		t.Fatalf("unmarshal RouterStatus: %v", err)
	}
	if len(routerSt.GetInstances()) != 1 || !routerSt.GetInstances()[0].GetServingFallback() || routerSt.GetInstances()[0].GetTargetPlanHash() != optimalPlan.GetPlanHash() {
		t.Fatalf("FleetInstance = %+v, want ServingFallback=true TargetPlanHash=%q", routerSt.GetInstances(), optimalPlan.GetPlanHash())
	}
	reqHTML := httptest.NewRequest(http.MethodGet, "/", nil)
	recHTML := httptest.NewRecorder()
	mgmtHandler.ServeHTTP(recHTML, reqHTML)
	if !strings.Contains(recHTML.Body.String(), "eager fallback") {
		t.Errorf("management HTML missing %q badge", "eager fallback")
	}

	// Default NewSession opens immediately on eager fallback and reports ServingFallback=true.
	sess, err := f.server.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("NewSession (default): %v", err)
	}
	if !sess.GetServingFallback() || sess.GetPlanHash() != fallbackPlan.GetPlanHash() {
		t.Fatalf("NewSession (default) = (serving_fallback=%v, plan_hash=%q), want (true, %q)", sess.GetServingFallback(), sess.GetPlanHash(), fallbackPlan.GetPlanHash())
	}

	// Strict NewSession (allow_fallback=false) declines eager fallback and returns a
	// retryable FailedPrecondition compiling status.
	_, strictErr := f.server.NewSession(ctx, &pb.NewSessionRequest{AllowFallback: proto.Bool(false)})
	if status.Code(strictErr) != codes.FailedPrecondition ||
		!strings.Contains(strictErr.Error(), "still loading") ||
		!strings.Contains(strictErr.Error(), "compiling") {
		t.Fatalf("strict NewSession while serving fallback = %v, want retryable FailedPrecondition with still loading + compiling", strictErr)
	}

	// Complete the background compile Job and upload packages: reconciler automatically
	// stages packages and hot-upgrades the executor to optimalPlan.
	f.store.putPackage("org/m", k1)
	f.store.putPackage("org/m", k2)
	job.Status.Succeeded = 1
	if _, err := f.clientset.BatchV1().Jobs(f.namespace).UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}

	waitForCondition(t, 3*time.Second, "hot-upgrade to optimal compiled plan", func() bool {
		cur := f.server.reconciler.Status(key)
		return cur.Phase == InstancePhasePassed && !cur.ServingFallback && cur.PlanHash == optimalPlan.GetPlanHash() && cur.TargetPlanHash == ""
	})

	f.exec.mu.Lock()
	loadsAfterUpgrade := f.exec.loads
	upgradedPlan := proto.Clone(f.exec.lastPlanFile).(*planpb.PlanFile)
	f.exec.mu.Unlock()
	if loadsAfterUpgrade != 2 {
		t.Errorf("executor loads after upgrade = %d, want 2 (fallback then compiled)", loadsAfterUpgrade)
	}
	if upgradedPlan.GetPlanHash() != optimalPlan.GetPlanHash() {
		t.Errorf("upgraded plan_hash = %q, want %q", upgradedPlan.GetPlanHash(), optimalPlan.GetPlanHash())
	}

	// Strict NewSession now succeeds on the optimal compiled plan.
	strictSess, err := f.server.NewSession(ctx, &pb.NewSessionRequest{AllowFallback: proto.Bool(false)})
	if err != nil {
		t.Fatalf("strict NewSession after upgrade: %v", err)
	}
	if strictSess.GetServingFallback() || strictSess.GetPlanHash() != optimalPlan.GetPlanHash() {
		t.Fatalf("strict NewSession after upgrade = (serving_fallback=%v, plan_hash=%q), want (false, %q)",
			strictSess.GetServingFallback(), strictSess.GetPlanHash(), optimalPlan.GetPlanHash())
	}
}

func TestEagerFallback_HotUpgradeWaitsForInFlightRequest(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	ctx = withTestPeer(ctx, "127.0.0.2")

	f := newPkgJobFixture(t, nil, nil, nil, "nvidia-l4", "g2-standard-48")
	// Wire a gating executor into the fixture's agent so we can pause ExecuteChat.
	gateExec := &chatGatingExecutor{
		loadingExecutor: loadingExecutor{
			acceptAnyGraph: true,
			probe:          probeJSONForMachine(t, "g2-standard-48"),
		},
		chatStarted: make(chan struct{}),
		chatGate:    make(chan struct{}),
	}
	gateAddr := startExecutor(t, gateExec)
	f.agent.mu.Lock()
	f.agent.endpoint = gateAddr
	f.agent.mu.Unlock()

	manifest := pkgTestManifest("org/m", "inflight-drain")
	key := artifactKey(manifest)
	seedRunningExecutorPod(t, f.clientset, f.namespace, key, "nvidia-l4", f.server.imageName, f.wsClient.URL(), manifest)

	pkgKey := strings.Repeat("f", 32)
	optimalPlan := testPackagedPlan(pkgKey)
	if err := kernelplan.EnsurePlanIdentity(optimalPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity: %v", err)
	}

	loadResp, err := f.server.LoadModel(ctx, &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: optimalPlan})
	if err != nil || !loadResp.GetServingFallback() {
		t.Fatalf("LoadModel = (%+v, %v), want ServingFallback=true", loadResp, err)
	}
	job := waitForJob(t, ctx, f.clientset, f.namespace)

	sess, err := f.server.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}

	// Start a Chat turn and wait until it is actively running on the executor.
	chatDone := make(chan error, 1)
	go func() {
		_, chatErr := f.server.Chat(ctx, &pb.ChatRequest{SessionId: sess.GetSessionId(), Text: "hello"})
		chatDone <- chatErr
	}()
	<-gateExec.chatStarted

	// Finish package compilation while Chat is still in flight.
	f.store.putPackage("org/m", pkgKey)
	job.Status.Succeeded = 1
	if _, err := f.clientset.BatchV1().Jobs(f.namespace).UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}

	// Reconciler must defer hot-upgrade while the turn is running.
	time.Sleep(80 * time.Millisecond)
	gateExec.mu.Lock()
	loadsDuringChat := gateExec.loads
	gateExec.mu.Unlock()
	if loadsDuringChat != 1 {
		t.Fatalf("executor loads while Chat is in flight = %d, want 1 (upgrade must wait)", loadsDuringChat)
	}

	// Release the in-flight Chat turn; hot-upgrade must proceed immediately afterward.
	close(gateExec.chatGate)
	if chatErr := <-chatDone; chatErr != nil {
		t.Fatalf("in-flight Chat failed: %v", chatErr)
	}

	waitForCondition(t, 3*time.Second, "hot-upgrade after in-flight turn completes", func() bool {
		cur := f.server.reconciler.Status(key)
		return cur.Phase == InstancePhasePassed && !cur.ServingFallback && cur.PlanHash == optimalPlan.GetPlanHash()
	})
}

func TestEagerFallback_BackgroundBuildFailureKeepsServingFallbackAndUnblocksStrict(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	ctx = withTestPeer(ctx, "127.0.0.3")

	f := newPkgJobFixture(t, nil, nil, nil, "nvidia-l4", "g2-standard-48")
	manifest := pkgTestManifest("org/m", "bg-fail")
	key := artifactKey(manifest)
	seedRunningExecutorPod(t, f.clientset, f.namespace, key, "nvidia-l4", f.server.imageName, f.wsClient.URL(), manifest)

	pkgKey := strings.Repeat("9", 32)
	optimalPlan := testPackagedPlan(pkgKey)

	loadResp, err := f.server.LoadModel(ctx, &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: optimalPlan})
	if err != nil || !loadResp.GetServingFallback() {
		t.Fatalf("LoadModel = (%+v, %v), want ServingFallback=true", loadResp, err)
	}
	job := waitForJob(t, ctx, f.clientset, f.namespace)

	// Record a compile failure and mark the background Job Failed.
	if err := f.wsClient.RecordCompileFailure(ctx, "org/m", &planpb.CompileFailure{
		Package: &planpb.Package{Name: "submod_0", Key: pkgKey},
		Reason:  "triton assertion failed",
	}); err != nil {
		t.Fatalf("RecordCompileFailure: %v", err)
	}
	job.Status.Conditions = []batchv1.JobCondition{{
		Type:   batchv1.JobFailed,
		Status: corev1.ConditionTrue,
		Reason: "BackoffLimitExceeded",
	}}
	if _, err := f.clientset.BatchV1().Jobs(f.namespace).UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}

	waitForCondition(t, 3*time.Second, "recorded build error on fallback instance", func() bool {
		cur := f.server.reconciler.Status(key)
		return cur.Phase == InstancePhasePassed && cur.ServingFallback && cur.LastError != nil
	})

	// Default clients keep serving on eager fallback without disruption.
	sess, err := f.server.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil || !sess.GetServingFallback() {
		t.Fatalf("default NewSession after background build failure = (%+v, %v), want fallback session", sess, err)
	}

	// Strict clients immediately receive the compile failure instead of waiting forever.
	_, strictErr := f.server.NewSession(ctx, &pb.NewSessionRequest{AllowFallback: proto.Bool(false)})
	if status.Code(strictErr) != codes.FailedPrecondition ||
		!strings.Contains(strictErr.Error(), "triton assertion failed") ||
		strings.Contains(strictErr.Error(), "still loading") {
		t.Fatalf("strict NewSession after background build failure = %v, want terminal compile failure", strictErr)
	}

	// Management UI must show "compile failed <hash>" rather than "compiling <hash>" once the build fails.
	shortTarget := shortHash(f.server.reconciler.Status(key).TargetPlanHash)
	if shortTarget == "" {
		t.Fatalf("TargetPlanHash is empty after terminal compile failure")
	}
	wantLabel := "compile failed " + shortTarget
	forbiddenLabel := "compiling " + shortTarget
	mgmtHandler := f.server.ManagementHandler()
	for _, path := range []string{"/", "/models/" + ModelSlug("org/m")} {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		rec := httptest.NewRecorder()
		mgmtHandler.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("GET %s status = %d, want 200", path, rec.Code)
		}
		body := rec.Body.String()
		if !strings.Contains(body, wantLabel) {
			t.Errorf("GET %s missing %q label after terminal compile failure", path, wantLabel)
		}
		if strings.Contains(body, forbiddenLabel) {
			t.Errorf("GET %s still shows %q after terminal compile failure", path, forbiddenLabel)
		}
	}

	// Reconciler must not create additional Jobs.
	time.Sleep(60 * time.Millisecond)
	jobsList, err := f.clientset.BatchV1().Jobs(f.namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("List jobs: %v", err)
	}
	if len(jobsList.Items) != 1 {
		t.Errorf("jobs created = %d, want 1", len(jobsList.Items))
	}
}

func TestEagerFallback_StrictLoadModelSkipsFallbackAndWaitsForCompiled(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	ctx = withTestPeer(ctx, "127.0.0.4")

	f := newPkgJobFixture(t, nil, nil, nil, "nvidia-l4", "g2-standard-48")
	manifest := pkgTestManifest("org/m", "strict-load")
	key := artifactKey(manifest)
	seedRunningExecutorPod(t, f.clientset, f.namespace, key, "nvidia-l4", f.server.imageName, f.wsClient.URL(), manifest)

	pkgKey := strings.Repeat("7", 32)
	optimalPlan := testPackagedPlan(pkgKey)
	if err := kernelplan.EnsurePlanIdentity(optimalPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity: %v", err)
	}

	loadDone := make(chan *pb.LoadModelResponse, 1)
	loadErrCh := make(chan error, 1)
	go func() {
		resp, err := f.server.LoadModel(ctx, &pb.LoadModelRequest{
			ManifestJson:  manifest,
			PlanFile:      optimalPlan,
			AllowFallback: proto.Bool(false),
		})
		if err != nil {
			loadErrCh <- err
			return
		}
		loadDone <- resp
	}()

	job := waitForJob(t, ctx, f.clientset, f.namespace)
	time.Sleep(60 * time.Millisecond)

	// LoadModel(allow_fallback=false) must still be waiting without loading eager fallback.
	select {
	case resp := <-loadDone:
		t.Fatalf("strict LoadModel returned early before compilation finished: %+v", resp)
	case err := <-loadErrCh:
		t.Fatalf("strict LoadModel failed early: %v", err)
	default:
	}
	f.exec.mu.Lock()
	loadsWhileCompiling := f.exec.loads
	f.exec.mu.Unlock()
	if loadsWhileCompiling != 0 {
		t.Fatalf("executor loads during strict compile = %d, want 0", loadsWhileCompiling)
	}
	if st := f.server.reconciler.Status(key); st.Phase != InstancePhaseLoading || !st.CompilingPackages {
		t.Fatalf("status during strict compile = %+v, want Loading with CompilingPackages=true", st)
	}

	// Finish package compilation; strict LoadModel completes on the compiled plan.
	f.store.putPackage("org/m", pkgKey)
	job.Status.Succeeded = 1
	if _, err := f.clientset.BatchV1().Jobs(f.namespace).UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}

	select {
	case err := <-loadErrCh:
		t.Fatalf("strict LoadModel failed: %v", err)
	case resp := <-loadDone:
		if !resp.GetSuccess() || resp.GetServingFallback() {
			t.Fatalf("strict LoadModelResponse = (success=%v, serving_fallback=%v), want (true, false)", resp.GetSuccess(), resp.GetServingFallback())
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for strict LoadModel")
	}

	f.exec.mu.Lock()
	loadsAfter := f.exec.loads
	loadedHash := f.exec.lastPlanFile.GetPlanHash()
	f.exec.mu.Unlock()
	if loadsAfter != 1 {
		t.Errorf("executor loads after strict compile = %d, want 1", loadsAfter)
	}
	if loadedHash != optimalPlan.GetPlanHash() {
		t.Errorf("loaded plan_hash = %q, want %q", loadedHash, optimalPlan.GetPlanHash())
	}
}

func TestEagerFallback_LocalAgentAsyncBuildAndHotUpgrade(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	ctx = withTestPeer(ctx, "127.0.0.5")

	st, ws := newPkgTestStore(t)

	// Start a fake compiler service that pauses until compileGate closes, then uploads the package.
	compLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen compiler: %v", err)
	}
	compileStarted := make(chan struct{})
	compileGate := make(chan struct{})
	pkgKey := strings.Repeat("5", 32)
	compSrv := grpc.NewServer()
	pb.RegisterCompilerServer(compSrv, &fakeCompilerRPC{
		store: st,
		onCompile: func(callCtx context.Context, req *pb.CompileRequest) (*pb.CompileResponse, error) {
			select {
			case <-compileStarted:
			default:
				close(compileStarted)
			}
			select {
			case <-compileGate:
			case <-callCtx.Done():
				return nil, callCtx.Err()
			}
			st.putPackage(req.GetModel(), pkgKey)
			return &pb.CompileResponse{
				Report: &planpb.PackageReport{
					Present: []*planpb.Package{{Name: "submod_0", Key: pkgKey}},
				},
			}, nil
		},
	})
	hs := health.NewServer()
	hs.SetServingStatus("", healthpb.HealthCheckResponse_SERVING)
	healthpb.RegisterHealthServer(compSrv, hs)
	go func() { _ = compSrv.Serve(compLis) }()
	t.Cleanup(func() {
		compSrv.Stop()
		_ = compLis.Close()
	})

	exec := &loadingExecutor{
		acceptAnyGraph: true,
		probe:          probeJSONForMachine(t, "g2-standard-48"),
	}
	execAddr := startExecutor(t, exec)
	agent := &storeBackedAgent{
		store:           st,
		endpoint:        execAddr,
		compilerAddr:    compLis.Addr().String(),
		softwareVersion: "deadbeef",
	}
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

	srv := NewServer(nil, "default", "vxpu-executor:v1", "nvidia-l4")
	srv.Reconciler().Stop()
	srv.UseWeightStore(ws)
	srv.UseLocalAgent(agentLis.Addr().String())
	srv.reconciler = NewModelReconciler(srv,
		WithPollInterval(15*time.Millisecond),
		WithResyncPeriod(0),
		WithKeepAlive(0),
	)
	srv.reconciler.Start(ctx)
	t.Cleanup(func() {
		_ = srv.Close()
	})

	manifest := pkgTestManifest("org/m", "local-async")
	key := artifactKey(manifest)
	optimalPlan := testPackagedPlan(pkgKey)
	if err := kernelplan.EnsurePlanIdentity(optimalPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity: %v", err)
	}

	// Default LoadModel must return immediately on eager fallback while the
	// local-agent compiler is blocked on compileGate.
	loadResp, err := srv.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: manifest,
		PlanFile:     optimalPlan,
	})
	if err != nil {
		t.Fatalf("LoadModel (local-agent fallback): %v", err)
	}
	if !loadResp.GetServingFallback() {
		t.Fatalf("LoadModelResponse.ServingFallback = false, want true while local compiler is running")
	}

	select {
	case <-compileStarted:
	case <-ctx.Done():
		t.Fatal("timed out waiting for background local-agent compiler to start")
	}

	// Unblock local-agent compilation: reconciler automatically hot-upgrades to optimalPlan.
	close(compileGate)
	waitForCondition(t, 3*time.Second, "local-agent hot-upgrade to optimal plan", func() bool {
		cur := srv.reconciler.Status(key)
		return cur.Phase == InstancePhasePassed && !cur.ServingFallback && cur.PlanHash == optimalPlan.GetPlanHash()
	})
}

func TestEagerFallback_ByNameStrictWaitsForCompilation(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newPkgJobFixture(t, nil, nil, nil, "nvidia-l4", "g2-standard-48")
	manifest := pkgTestManifest("org/m", "by-name-fallback")
	key := artifactKey(manifest)
	seedRunningExecutorPod(t, f.clientset, f.namespace, key, "nvidia-l4", f.server.imageName, f.wsClient.URL(), manifest)

	const commit = "0123456789abcdef0123"
	f.store.mu.Lock()
	f.store.manifests["org/m:main"] = []byte(`{"annotations":{"` + weightstore.AnnotationHubCommit + `":"` + commit + `"}}`)
	f.store.mu.Unlock()

	pkgKey := strings.Repeat("8", 32)
	optimalPlan := testPackagedPlan(pkgKey)
	if err := kernelplan.EnsurePlanIdentity(optimalPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity: %v", err)
	}
	fallbackPlan, err := kernelplan.EagerFallbackPlan(optimalPlan)
	if err != nil {
		t.Fatalf("EagerFallbackPlan: %v", err)
	}

	tag := artifactTag(commit, f.server.imageName)
	artifactRef := "vxpu-artifacts/org/m:" + tag
	f.server.mu.Lock()
	f.server.loadedTags[tag] = key
	f.server.keyModel[key] = modelRef{Model: "org/m", Commit: commit, Artifact: artifactRef}
	f.server.mu.Unlock()
	f.server.reconciler.SetDesired(InstanceDesired{
		Key:      key,
		Model:    "org/m",
		Artifact: artifactRef,
		Request:  &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: optimalPlan},
		ByName:   true,
	})

	// Default NewSession(Model: "org/m") serves immediately on eager fallback.
	sess, err := f.server.NewSession(ctx, &pb.NewSessionRequest{Model: "org/m"})
	if err != nil {
		t.Fatalf("NewSession(Model) default: %v", err)
	}
	if !sess.GetServingFallback() || sess.GetPlanHash() != fallbackPlan.GetPlanHash() {
		t.Fatalf("NewSession(Model) default = (serving_fallback=%v, plan_hash=%q), want (true, %q)",
			sess.GetServingFallback(), sess.GetPlanHash(), fallbackPlan.GetPlanHash())
	}

	job := waitForJob(t, ctx, f.clientset, f.namespace)

	// Strict NewSession(Model: "org/m", AllowFallback: false) returns retryable
	// compiling status while the background compile Job is running.
	_, strictErr := f.server.NewSession(ctx, &pb.NewSessionRequest{
		Model:         "org/m",
		AllowFallback: proto.Bool(false),
	})
	if status.Code(strictErr) != codes.FailedPrecondition ||
		!strings.Contains(strictErr.Error(), "still loading") ||
		!strings.Contains(strictErr.Error(), "compiling") {
		t.Fatalf("strict NewSession(Model) while compiling = %v, want retryable FailedPrecondition", strictErr)
	}

	// Finish compilation -> automatic hot-upgrade -> strict NewSession(Model) succeeds on optimalPlan.
	f.store.putPackage("org/m", pkgKey)
	job.Status.Succeeded = 1
	if _, err := f.clientset.BatchV1().Jobs(f.namespace).UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}
	waitForCondition(t, 3*time.Second, "by-name hot-upgrade to optimal plan", func() bool {
		cur := f.server.reconciler.Status(key)
		return cur.Phase == InstancePhasePassed && !cur.ServingFallback && cur.PlanHash == optimalPlan.GetPlanHash()
	})

	strictSess, err := f.server.NewSession(ctx, &pb.NewSessionRequest{
		Model:         "org/m",
		AllowFallback: proto.Bool(false),
	})
	if err != nil {
		t.Fatalf("strict NewSession(Model) after upgrade: %v", err)
	}
	if strictSess.GetServingFallback() || strictSess.GetPlanHash() != optimalPlan.GetPlanHash() {
		t.Fatalf("strict NewSession(Model) after upgrade = (serving_fallback=%v, plan_hash=%q), want (false, %q)",
			strictSess.GetServingFallback(), strictSess.GetPlanHash(), optimalPlan.GetPlanHash())
	}
}

func TestDesiredEqual_AllowFallbackNormalization(t *testing.T) {
	base := func(allow *bool) InstanceDesired {
		return InstanceDesired{
			Key:   "k",
			Model: "org/m",
			Request: &pb.LoadModelRequest{
				ManifestJson:  `{"source":{"repo":"org/m"}}`,
				AllowFallback: allow,
			},
		}
	}

	if !desiredEqual(base(nil), base(proto.Bool(true)), false) {
		t.Errorf("nil and true AllowFallback must be equal while not compiled")
	}
	if !desiredEqual(base(proto.Bool(true)), base(nil), false) {
		t.Errorf("true and nil AllowFallback must be equal while not compiled")
	}
	if !desiredEqual(base(nil), base(proto.Bool(false)), false) {
		t.Errorf("nil -> false must not bump generation and disrupt live eager fallback")
	}
	if desiredEqual(base(proto.Bool(false)), base(nil), false) {
		t.Errorf("false -> nil must bump generation before compiled plan is active")
	}
	if desiredEqual(base(proto.Bool(false)), base(proto.Bool(true)), false) {
		t.Errorf("false -> true must bump generation before compiled plan is active")
	}
	if !desiredEqual(base(proto.Bool(false)), base(proto.Bool(true)), true) {
		t.Errorf("false -> true must not bump generation once compiled plan is active")
	}
}

func TestEagerFallback_NewSessionPropagatesUpgradeRefusal(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	ctx = withTestPeer(ctx, "127.0.0.6")

	srv := NewServer(nil, "default", "vxpu-executor:v1", "nvidia-l4")
	srv.Reconciler().Stop()
	srv.reconciler = NewModelReconciler(srv, WithPollInterval(15*time.Millisecond), WithResyncPeriod(0), WithKeepAlive(0))
	t.Cleanup(func() { _ = srv.Close() })

	const key = "upgrade-refuse-key"
	gen := srv.reconciler.SetDesired(InstanceDesired{
		Key:   key,
		Model: "org/m",
	})
	srv.reconciler.setStatus(ctx, key, InstanceStatus{
		Phase:              InstancePhaseLoading,
		ObservedGeneration: gen,
		Upgrading:          true,
		TargetPlanHash:     "optimal-hash",
	})
	srv.mu.Lock()
	srv.peerToModel[getPeerKey(ctx)] = key
	srv.mu.Unlock()

	errCh := make(chan error, 1)
	go func() {
		_, err := srv.NewSession(ctx, &pb.NewSessionRequest{})
		errCh <- err
	}()

	time.Sleep(30 * time.Millisecond)
	refusalErr := status.Error(codes.FailedPrecondition, "golden check failed: token mismatch")
	srv.reconciler.setStatus(ctx, key, InstanceStatus{
		Phase:              InstancePhaseRefused,
		ObservedGeneration: gen,
		LastError:          refusalErr,
	})

	select {
	case err := <-errCh:
		if status.Code(err) != codes.FailedPrecondition || !strings.Contains(err.Error(), "token mismatch") {
			t.Fatalf("NewSession after upgrade refusal = %v, want FailedPrecondition with token mismatch", err)
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for NewSession to propagate upgrade refusal")
	}
}

func TestEagerFallback_DeleteDesiredCleansUpLocalBuild(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	st, ws := newPkgTestStore(t)
	compLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen compiler: %v", err)
	}
	compileStarted := make(chan struct{})
	compileCanceled := make(chan struct{})
	pkgKey := strings.Repeat("4", 32)
	compSrv := grpc.NewServer()
	pb.RegisterCompilerServer(compSrv, &fakeCompilerRPC{
		store: st,
		onCompile: func(callCtx context.Context, _ *pb.CompileRequest) (*pb.CompileResponse, error) {
			select {
			case <-compileStarted:
			default:
				close(compileStarted)
			}
			<-callCtx.Done()
			close(compileCanceled)
			return nil, callCtx.Err()
		},
	})
	hs := health.NewServer()
	hs.SetServingStatus("", healthpb.HealthCheckResponse_SERVING)
	healthpb.RegisterHealthServer(compSrv, hs)
	go func() { _ = compSrv.Serve(compLis) }()
	t.Cleanup(func() {
		compSrv.Stop()
		_ = compLis.Close()
	})

	exec := &loadingExecutor{acceptAnyGraph: true, probe: probeJSONForMachine(t, "g2-standard-48")}
	execAddr := startExecutor(t, exec)
	agent := &storeBackedAgent{store: st, endpoint: execAddr, compilerAddr: compLis.Addr().String(), softwareVersion: "deadbeef"}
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

	srv := NewServer(nil, "default", "vxpu-executor:v1", "nvidia-l4")
	srv.Reconciler().Stop()
	srv.UseWeightStore(ws)
	srv.UseLocalAgent(agentLis.Addr().String())
	srv.reconciler = NewModelReconciler(srv, WithPollInterval(15*time.Millisecond), WithResyncPeriod(0), WithKeepAlive(0))
	srv.reconciler.Start(ctx)
	t.Cleanup(func() { _ = srv.Close() })

	manifest := pkgTestManifest("org/m", "local-cleanup")
	key := artifactKey(manifest)
	optimalPlan := testPackagedPlan(pkgKey)
	if _, err := srv.LoadModel(ctx, &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: optimalPlan}); err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	<-compileStarted

	srv.reconciler.DeleteDesired(key)
	select {
	case <-compileCanceled:
	case <-ctx.Done():
		t.Fatal("timed out waiting for abandoned local build to cancel on DeleteDesired")
	}

	srv.reconciler.mu.RLock()
	remaining := len(srv.reconciler.localBuilds)
	srv.reconciler.mu.RUnlock()
	if remaining != 0 {
		t.Errorf("localBuilds len after DeleteDesired = %d, want 0", remaining)
	}
}

// upgradePausingExecutor pauses the second LoadModel call (the hot-upgrade) so a
// test can verify that Upgrading status and the turn gate are active before
// LoadModel returns.
type upgradePausingExecutor struct {
	loadingExecutor
	upgradeStarted chan struct{}
	upgradeGate    chan struct{}
}

func (e *upgradePausingExecutor) LoadModel(ctx context.Context, req *pb.LoadModelRequest) (*pb.LoadModelResponse, error) {
	e.mu.Lock()
	isUpgrade := e.loads >= 1
	e.mu.Unlock()
	if isUpgrade {
		select {
		case <-e.upgradeStarted:
		default:
			close(e.upgradeStarted)
		}
		select {
		case <-e.upgradeGate:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	return e.loadingExecutor.LoadModel(ctx, req)
}

func TestEagerFallback_UpgradeGateBlocksTurnsAndPublishesUpgradingBeforeLoadModel(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	ctx = withTestPeer(ctx, "127.0.0.7")

	f := newPkgJobFixture(t, nil, nil, nil, "nvidia-l4", "g2-standard-48")
	pauseExec := &upgradePausingExecutor{
		loadingExecutor: loadingExecutor{
			acceptAnyGraph: true,
			probe:          probeJSONForMachine(t, "g2-standard-48"),
		},
		upgradeStarted: make(chan struct{}),
		upgradeGate:    make(chan struct{}),
	}
	pauseAddr := startExecutor(t, pauseExec)
	f.agent.mu.Lock()
	f.agent.endpoint = pauseAddr
	f.agent.mu.Unlock()

	manifest := pkgTestManifest("org/m", "upgrade-gate")
	key := artifactKey(manifest)
	seedRunningExecutorPod(t, f.clientset, f.namespace, key, "nvidia-l4", f.server.imageName, f.wsClient.URL(), manifest)

	pkgKey := strings.Repeat("3", 32)
	optimalPlan := testPackagedPlan(pkgKey)
	if err := kernelplan.EnsurePlanIdentity(optimalPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity: %v", err)
	}

	if resp, err := f.server.LoadModel(ctx, &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: optimalPlan}); err != nil || !resp.GetServingFallback() {
		t.Fatalf("LoadModel = (%+v, %v), want ServingFallback=true", resp, err)
	}
	job := waitForJob(t, ctx, f.clientset, f.namespace)

	// Finish package compilation; tryUpgradeFallback pauses inside LoadModel.
	f.store.putPackage("org/m", pkgKey)
	job.Status.Succeeded = 1
	if _, err := f.clientset.BatchV1().Jobs(f.namespace).UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}
	<-pauseExec.upgradeStarted

	// While LoadModel is in flight, Upgrading must already be published,
	// BeginRequest/Chat must reject new turns with a reloading error, and
	// executorEndpoint (used by stateless RPCs and by-name NewSession) must wait
	// cleanly until the upgrade finishes rather than failing with "call LoadModel".
	st := f.server.reconciler.Status(key)
	if st.Phase != InstancePhaseLoading || !st.Upgrading {
		t.Fatalf("status during upgrade LoadModel = %+v, want Loading with Upgrading=true", st)
	}
	if endTurn, ok := f.server.reconciler.BeginRequest(key); ok {
		endTurn()
		t.Fatalf("BeginRequest succeeded while upgrade gate was claimed")
	}
	_, chatErr := f.server.Chat(ctx, &pb.ChatRequest{SessionId: key + ":s1", Text: "hi"})
	if status.Code(chatErr) != codes.FailedPrecondition || !strings.Contains(chatErr.Error(), "being reloaded") {
		t.Fatalf("Chat during upgrade = %v, want FailedPrecondition with being reloaded", chatErr)
	}

	epCh := make(chan string, 1)
	epErrCh := make(chan error, 1)
	go func() {
		ep, err := f.server.executorEndpoint(ctx, key)
		if err != nil {
			epErrCh <- err
			return
		}
		epCh <- ep
	}()

	// A concurrent NewSession arriving mid-LoadModel must wait cleanly and open
	// on the upgraded compiled plan once LoadModel finishes.
	sessCh := make(chan *pb.NewSessionResponse, 1)
	sessErrCh := make(chan error, 1)
	go func() {
		resp, err := f.server.NewSession(ctx, &pb.NewSessionRequest{})
		if err != nil {
			sessErrCh <- err
			return
		}
		sessCh <- resp
	}()

	close(pauseExec.upgradeGate)
	select {
	case err := <-epErrCh:
		t.Fatalf("executorEndpoint during upgrade failed: %v", err)
	case ep := <-epCh:
		if ep != pauseAddr {
			t.Fatalf("executorEndpoint after upgrade = %q, want %q", ep, pauseAddr)
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for executorEndpoint across upgrade")
	}
	select {
	case err := <-sessErrCh:
		t.Fatalf("NewSession during upgrade failed: %v", err)
	case resp := <-sessCh:
		if resp.GetServingFallback() || resp.GetPlanHash() != optimalPlan.GetPlanHash() {
			t.Fatalf("NewSession after upgrade = (serving_fallback=%v, plan_hash=%q), want (false, %q)",
				resp.GetServingFallback(), resp.GetPlanHash(), optimalPlan.GetPlanHash())
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for NewSession across upgrade")
	}
}

func TestEagerFallback_LocalCompilerInternalFailureStopsLoopAndUnblocksStrict(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	ctx = withTestPeer(ctx, "127.0.0.8")

	st, ws := newPkgTestStore(t)
	compLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen compiler: %v", err)
	}
	var compileCalls atomic.Int32
	pkgKey := strings.Repeat("2", 32)
	compSrv := grpc.NewServer()
	pb.RegisterCompilerServer(compSrv, &fakeCompilerRPC{
		store: st,
		onCompile: func(_ context.Context, _ *pb.CompileRequest) (*pb.CompileResponse, error) {
			compileCalls.Add(1)
			return nil, status.Error(codes.Internal, "compiler subprocess exited with code 1")
		},
	})
	hs := health.NewServer()
	hs.SetServingStatus("", healthpb.HealthCheckResponse_SERVING)
	healthpb.RegisterHealthServer(compSrv, hs)
	go func() { _ = compSrv.Serve(compLis) }()
	t.Cleanup(func() {
		compSrv.Stop()
		_ = compLis.Close()
	})

	exec := &loadingExecutor{acceptAnyGraph: true, probe: probeJSONForMachine(t, "g2-standard-48")}
	execAddr := startExecutor(t, exec)
	agent := &storeBackedAgent{store: st, endpoint: execAddr, compilerAddr: compLis.Addr().String(), softwareVersion: "deadbeef"}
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

	srv := NewServer(nil, "default", "vxpu-executor:v1", "nvidia-l4")
	srv.Reconciler().Stop()
	srv.UseWeightStore(ws)
	srv.UseLocalAgent(agentLis.Addr().String())
	srv.reconciler = NewModelReconciler(srv, WithPollInterval(15*time.Millisecond), WithResyncPeriod(0), WithKeepAlive(0))
	srv.reconciler.Start(ctx)
	t.Cleanup(func() { _ = srv.Close() })

	manifest := pkgTestManifest("org/m", "local-internal-fail")
	key := artifactKey(manifest)
	optimalPlan := testPackagedPlan(pkgKey)

	loadResp, err := srv.LoadModel(ctx, &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: optimalPlan})
	if err != nil || !loadResp.GetServingFallback() {
		t.Fatalf("LoadModel = (%+v, %v), want ServingFallback=true", loadResp, err)
	}

	waitForCondition(t, 3*time.Second, "terminal Internal error recorded on fallback instance", func() bool {
		cur := srv.reconciler.Status(key)
		return cur.Phase == InstancePhasePassed && cur.ServingFallback && cur.LastError != nil
	})

	// Strict callers must immediately receive the Internal failure instead of hanging.
	_, strictErr := srv.NewSession(ctx, &pb.NewSessionRequest{AllowFallback: proto.Bool(false)})
	if status.Code(strictErr) != codes.Internal || !strings.Contains(strictErr.Error(), "exited with code 1") {
		t.Fatalf("strict NewSession after Internal compiler crash = %v, want Internal error", strictErr)
	}
	if _, waitErr := srv.reconciler.WaitCompiled(ctx, key, 1); waitErr != nil {
		t.Fatalf("WaitCompiled returned unexpected wait error: %v", waitErr)
	}

	// Reconciler must stop retrying instead of looping every pollInterval.
	time.Sleep(80 * time.Millisecond)
	if got := compileCalls.Load(); got != 1 {
		t.Errorf("compiler calls = %d, want 1 (must not recompile in a loop)", got)
	}
}
