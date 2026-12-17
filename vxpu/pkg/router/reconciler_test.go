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
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/util/workqueue"
)

type reconcilerFixture struct {
	server      *Server
	reconciler  *ModelReconciler
	exec        *fakeExecutor
	agent       *fakeAgent
	instanceKey string
	desired     InstanceDesired
	execAddr    string
	limiter     workqueue.TypedRateLimiter[string]
}

func newReconcilerFixture(t *testing.T, golden *planpb.GoldenFile) *reconcilerFixture {
	t.Helper()

	exec := &fakeExecutor{}
	execAddr := startExecutor(t, exec)
	agent := &fakeAgent{endpoint: execAddr}

	instanceKey := "test-instance-key"
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "vxpu-executor-" + instanceKey, Namespace: "default"},
		Status:     corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "127.0.0.1"},
	}
	clientset := fake.NewSimpleClientset(pod)
	s := NewServer(clientset, "default", "img", "")
	s.executorPort = testAddrPort(t, execAddr)
	s.agentDialer = fakeAgentDialer(t, agent)

	fastLimiter := workqueue.NewTypedItemExponentialFailureRateLimiter[string](2*time.Millisecond, 20*time.Millisecond)
	recon := NewModelReconciler(s, WithRateLimiter(fastLimiter), WithPollInterval(2*time.Millisecond))

	desired := InstanceDesired{
		Key:     instanceKey,
		Model:   "m",
		Request: &pb.LoadModelRequest{ManifestJson: `{"model":"m"}`},
		Golden:  golden,
	}

	return &reconcilerFixture{
		server:      s,
		reconciler:  recon,
		exec:        exec,
		agent:       agent,
		instanceKey: instanceKey,
		desired:     desired,
		execAddr:    execAddr,
		limiter:     fastLimiter,
	}
}

// Drive through: not loaded → loading → checking → passed.
func TestModelReconciler_SuccessPath_NotLoadedToPassed(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	golden := &planpb.GoldenFile{
		Format:          "vxpu-golden/1",
		TokensPerPrompt: 3,
		Prompts:         []*planpb.GoldenPrompt{{Ids: []int32{1, 2}, Tokens: []int32{10, 20, 30}}},
	}
	f := newReconcilerFixture(t, golden)
	f.reconciler.Start(ctx)
	defer f.reconciler.Stop()

	if st := f.reconciler.Status(f.instanceKey); st.Phase != InstancePhaseNotLoaded {
		t.Fatalf("initial phase = %v, want %v", st.Phase, InstancePhaseNotLoaded)
	}

	f.reconciler.SetDesired(f.desired)

	for {
		st := f.reconciler.Status(f.instanceKey)
		if st.Phase == InstancePhasePassed {
			if st.LastError != nil {
				t.Errorf("expected LastError nil, got %v", st.LastError)
			}
			if !st.NextAttempt.IsZero() {
				t.Errorf("expected NextAttempt zero on passed, got %v", st.NextAttempt)
			}
			if st.ObservedGeneration != 1 {
				t.Errorf("ObservedGeneration = %d, want 1", st.ObservedGeneration)
			}
			break
		}
		select {
		case <-ctx.Done():
			t.Fatalf("timed out waiting for passed; last status: %v", st)
		case <-time.After(5 * time.Millisecond):
		}
	}

	f.exec.mu.Lock()
	loads := f.exec.loads
	f.exec.mu.Unlock()
	if loads != 1 {
		t.Errorf("loads = %d, want 1", loads)
	}
}

// A changed desired state is detected and applied on the executor.
func TestModelReconciler_ChangedDesiredState_AppliesNewLoad(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)
	f.reconciler.Start(ctx)
	defer f.reconciler.Stop()

	f.reconciler.SetDesired(f.desired)

	for {
		st := f.reconciler.Status(f.instanceKey)
		if st.Phase == InstancePhasePassed {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatalf("timed out waiting for initial passed; last status: %v", st)
		case <-time.After(5 * time.Millisecond):
		}
	}

	f.exec.mu.Lock()
	loadsBefore := f.exec.loads
	f.exec.mu.Unlock()
	if loadsBefore != 1 {
		t.Fatalf("expected 1 load, got %d", loadsBefore)
	}

	// Update desired state with a different execution plan.
	newDesired := f.desired
	newDesired.Request = &pb.LoadModelRequest{
		ManifestJson: `{"model":"m"}`,
		Plan:         map[string]string{"VXPU_EXPERT_MAILBOXES": "1"},
	}
	f.reconciler.SetDesired(newDesired)

	// Wait for passed on generation 2.
	for {
		st := f.reconciler.Status(f.instanceKey)
		if st.Phase == InstancePhasePassed && st.ObservedGeneration == 2 {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatalf("timed out waiting for generation 2 passed; last status: %v", st)
		case <-time.After(5 * time.Millisecond):
		}
	}

	f.exec.mu.Lock()
	loadsAfter := f.exec.loads
	plan := f.exec.lastPlan
	f.exec.mu.Unlock()

	if loadsAfter != 2 {
		t.Errorf("expected 2 loads after desired state change, got %d", loadsAfter)
	}
	if plan["VXPU_EXPERT_MAILBOXES"] != "1" {
		t.Errorf("executor did not receive new plan: %v", plan)
	}
}

// A stale run cannot overwrite the status of a newer desired state generation.
func TestModelReconciler_StaleRunResultDiscarded(t *testing.T) {
	f := newReconcilerFixture(t, nil)
	f.reconciler.SetDesired(f.desired) // generation 1
	d2 := f.desired
	d2.Request = &pb.LoadModelRequest{
		ManifestJson: `{"model":"m2"}`,
	}
	f.reconciler.SetDesired(d2) // generation 2

	f.reconciler.setStatus(t.Context(), f.instanceKey, InstanceStatus{
		Phase:              InstancePhasePassed,
		ObservedGeneration: 1,
	})

	st := f.reconciler.Status(f.instanceKey)
	if st.ObservedGeneration != 2 || st.Phase != InstancePhaseNotLoaded {
		t.Errorf("status = %v (gen %d), want phase %v (gen 2)", st.Phase, st.ObservedGeneration, InstancePhaseNotLoaded)
	}
}

// Reconciling an already-passed instance does not repeat golden verification.
func TestModelReconciler_ReconcilingPassedInstanceDoesNotRepeatGoldenCheck(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	golden := &planpb.GoldenFile{
		Format:          "vxpu-golden/1",
		TokensPerPrompt: 3,
		Prompts:         []*planpb.GoldenPrompt{{Ids: []int32{1, 2}, Tokens: []int32{10, 20, 30}}},
	}
	f := newReconcilerFixture(t, golden)
	f.reconciler.Start(ctx)
	defer f.reconciler.Stop()

	f.reconciler.SetDesired(f.desired)

	for {
		st := f.reconciler.Status(f.instanceKey)
		if st.Phase == InstancePhasePassed {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatalf("timed out waiting for passed; last status: %v", st)
		case <-time.After(5 * time.Millisecond):
		}
	}

	f.exec.mu.Lock()
	sessionsBefore := f.exec.sessions
	f.exec.mu.Unlock()
	if sessionsBefore != 1 {
		t.Fatalf("expected 1 session for golden check, got %d", sessionsBefore)
	}

	for i := 0; i < 5; i++ {
		f.reconciler.Enqueue(f.instanceKey)
		time.Sleep(10 * time.Millisecond)
	}

	f.exec.mu.Lock()
	sessionsAfter := f.exec.sessions
	f.exec.mu.Unlock()

	if sessionsAfter != sessionsBefore {
		t.Errorf("golden verification was repeated on passed instance: %d -> %d", sessionsBefore, sessionsAfter)
	}
}

// Asynchronous loading reports loading without blocking other instances from reconciling.
func TestModelReconciler_AsynchronousLoadingDoesNotBlockOtherInstances(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)
	f.exec.mu.Lock()
	f.exec.state = pb.LoadState_LOAD_STATE_LOADING
	f.exec.mu.Unlock()

	f.reconciler.SetDesired(f.desired)

	// Step 1: observes loading state.
	if !f.reconciler.ProcessNext(ctx) {
		t.Fatal("ProcessNext returned false")
	}

	st := f.reconciler.Status(f.instanceKey)
	if st.Phase != InstancePhaseLoading {
		t.Errorf("status = %v, want %v", st.Phase, InstancePhaseLoading)
	}

	// Instance B runs on its own pod (127.0.0.2) with its own executor and agent.
	execB := &fakeExecutor{state: pb.LoadState_LOAD_STATE_READY}
	execAddrB := startExecutor(t, execB)
	agentB := &fakeAgent{endpoint: execAddrB}
	agentAddrB := startAgent(t, agentB)

	origDialer := f.server.agentDialer
	f.server.agentDialer = func(host string) (*grpc.ClientConn, error) {
		if strings.HasPrefix(host, "127.0.0.2") {
			return grpc.NewClient(agentAddrB, grpc.WithTransportCredentials(insecure.NewCredentials()))
		}
		return origDialer(host)
	}

	instanceBKey := "instance-b-key"
	podB := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "vxpu-executor-" + instanceBKey, Namespace: "default"},
		Status:     corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "127.0.0.2"},
	}
	_, _ = f.server.clientset.CoreV1().Pods("default").Create(ctx, podB, metav1.CreateOptions{})

	desiredB := InstanceDesired{
		Key:     instanceBKey,
		Model:   "mB",
		Request: &pb.LoadModelRequest{ManifestJson: `{"model":"mB"}`},
	}

	f.reconciler.SetDesired(desiredB)
	f.reconciler.Start(ctx)
	defer f.reconciler.Stop()

	for {
		if f.reconciler.Status(instanceBKey).Phase == InstancePhasePassed {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatalf("timed out waiting for instance B to pass; last status: %v", f.reconciler.Status(instanceBKey))
		case <-time.After(5 * time.Millisecond):
		}
	}

	stA := f.reconciler.Status(f.instanceKey)
	if stA.Phase != InstancePhaseLoading {
		t.Errorf("instance A phase = %v, want %v", stA.Phase, InstancePhaseLoading)
	}
}

// Runtime crash during golden checks marks the instance failed with error and next attempt.
func TestModelReconciler_RuntimeCrashDuringGoldenCheckMarksFailed(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	golden := &planpb.GoldenFile{
		Format:          "vxpu-golden/1",
		TokensPerPrompt: 3,
		Prompts:         []*planpb.GoldenPrompt{{Ids: []int32{1, 2}, Tokens: []int32{10, 20, 30}}},
	}
	f := newReconcilerFixture(t, golden)

	f.exec.mu.Lock()
	f.exec.execErr = status.Error(codes.Unavailable, "runtime crashed")
	f.exec.mu.Unlock()

	f.agent.mu.Lock()
	f.agent.processStatus = &pb.ProcessStatus{
		Id:     "executor",
		State:  "killed by signal 9",
		Output: "OOMKilled during golden inference",
	}
	f.agent.mu.Unlock()

	f.reconciler.SetDesired(f.desired)

	if !f.reconciler.ProcessNext(ctx) {
		t.Fatal("ProcessNext returned false")
	}

	st := f.reconciler.Status(f.instanceKey)
	if st.Phase != InstancePhaseFailed {
		t.Fatalf("phase = %v, want %v", st.Phase, InstancePhaseFailed)
	}
	if !strings.Contains(st.LastError.Error(), "killed by signal 9") || !strings.Contains(st.LastError.Error(), "OOMKilled") {
		t.Errorf("LastError = %v, want signal 9 and OOMKilled", st.LastError)
	}
	if st.NextAttempt.IsZero() {
		t.Error("expected non-zero NextAttempt for failed instance")
	}
}

// Refused plan stops retrying.
func TestModelReconciler_RefusedPlan_NoFurtherAttempts(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)
	f.exec.mu.Lock()
	f.exec.loadErr = status.Error(codes.InvalidArgument, "invalid plan switches")
	f.exec.mu.Unlock()

	f.reconciler.Start(ctx)
	defer f.reconciler.Stop()

	f.reconciler.SetDesired(f.desired)

	for {
		st := f.reconciler.Status(f.instanceKey)
		if st.Phase == InstancePhaseRefused {
			if !strings.Contains(st.LastError.Error(), "invalid plan switches") {
				t.Errorf("LastError %v does not contain refusal reason", st.LastError)
			}
			break
		}
		select {
		case <-ctx.Done():
			t.Fatalf("timed out waiting for refused; last status: %v", st)
		case <-time.After(5 * time.Millisecond):
		}
	}

	f.exec.mu.Lock()
	initialLoads := f.exec.loads
	f.exec.mu.Unlock()

	for i := 0; i < 5; i++ {
		f.reconciler.Enqueue(f.instanceKey)
		time.Sleep(10 * time.Millisecond)
	}

	f.exec.mu.Lock()
	afterLoads := f.exec.loads
	f.exec.mu.Unlock()

	if afterLoads != initialLoads {
		t.Errorf("refused plan had further attempts: %d -> %d", initialLoads, afterLoads)
	}
}

// Golden mismatch stops retrying.
func TestModelReconciler_GoldenMismatch_RefusedWithNoFurtherAttempts(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	golden := &planpb.GoldenFile{
		Format:          "vxpu-golden/1",
		TokensPerPrompt: 3,
		Prompts:         []*planpb.GoldenPrompt{{Ids: []int32{1, 2}, Tokens: []int32{10, 20, 30}}},
	}
	f := newReconcilerFixture(t, golden)
	f.exec.mu.Lock()
	f.exec.tokens = [][]int32{{10, 999, 30}}
	f.exec.mu.Unlock()

	f.reconciler.Start(ctx)
	defer f.reconciler.Stop()

	f.reconciler.SetDesired(f.desired)

	for {
		st := f.reconciler.Status(f.instanceKey)
		if st.Phase == InstancePhaseRefused {
			if !strings.Contains(st.LastError.Error(), "position 1") {
				t.Errorf("LastError %v does not contain mismatch info", st.LastError)
			}
			break
		}
		select {
		case <-ctx.Done():
			t.Fatalf("timed out waiting for refused; last status: %v", st)
		case <-time.After(5 * time.Millisecond):
		}
	}

	f.exec.mu.Lock()
	initialLoads := f.exec.loads
	f.exec.mu.Unlock()

	for i := 0; i < 5; i++ {
		f.reconciler.Enqueue(f.instanceKey)
		time.Sleep(10 * time.Millisecond)
	}

	f.exec.mu.Lock()
	afterLoads := f.exec.loads
	f.exec.mu.Unlock()

	if afterLoads != initialLoads {
		t.Errorf("golden mismatch had further attempts: %d -> %d", initialLoads, afterLoads)
	}
}

// Runtime dies with exit status, then recovers to passed on later attempt.
func TestModelReconciler_RuntimeDiesThenRecovers(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)

	f.agent.mu.Lock()
	f.agent.processStatus = &pb.ProcessStatus{
		Id:     "executor",
		State:  "killed by signal 9",
		Output: "fatal: OOMKilled",
	}
	f.agent.mu.Unlock()

	f.reconciler.SetDesired(f.desired)

	if !f.reconciler.ProcessNext(ctx) {
		t.Fatal("ProcessNext returned false")
	}

	st := f.reconciler.Status(f.instanceKey)
	if st.Phase != InstancePhaseFailed {
		t.Fatalf("phase = %v, want %v", st.Phase, InstancePhaseFailed)
	}
	if !strings.Contains(st.LastError.Error(), "killed by signal 9") || !strings.Contains(st.LastError.Error(), "OOMKilled") {
		t.Errorf("LastError = %v, want signal 9 and OOMKilled", st.LastError)
	}
	if st.NextAttempt.IsZero() {
		t.Error("expected non-zero NextAttempt for failed instance")
	}

	f.agent.mu.Lock()
	stopCalls := len(f.agent.stopCalls)
	f.agent.mu.Unlock()
	if stopCalls == 0 {
		t.Errorf("expected StopProcess call on agent for dead runtime")
	}

	f.reconciler.Start(ctx)
	defer f.reconciler.Stop()

	for {
		current := f.reconciler.Status(f.instanceKey)
		if current.Phase == InstancePhasePassed {
			if current.LastError != nil {
				t.Errorf("recovered instance has non-nil LastError: %v", current.LastError)
			}
			if !current.NextAttempt.IsZero() {
				t.Errorf("recovered instance has non-zero NextAttempt: %v", current.NextAttempt)
			}
			break
		}
		select {
		case <-ctx.Done():
			t.Fatalf("timed out waiting for recovery to passed; last status: %v", current)
		case <-time.After(5 * time.Millisecond):
		}
	}
}

// Dynamic port connections are cleaned up on runtime crash rather than leaked.
func TestModelReconciler_DynamicPortConnectionCleanedUpOnCrash(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)
	f.reconciler.SetDesired(f.desired)

	if !f.reconciler.ProcessNext(ctx) {
		t.Fatal("ProcessNext returned false")
	}

	f.server.mu.RLock()
	connsBefore := len(f.server.conns)
	f.server.mu.RUnlock()
	if connsBefore == 0 {
		t.Fatal("expected at least one pooled connection")
	}

	f.agent.mu.Lock()
	f.agent.processStatus = &pb.ProcessStatus{
		Id:     "executor",
		State:  "exited with code 1",
		Output: "segmentation fault",
	}
	f.agent.mu.Unlock()

	f.reconciler.Enqueue(f.instanceKey)

	if !f.reconciler.ProcessNext(ctx) {
		t.Fatal("ProcessNext returned false")
	}

	f.server.mu.RLock()
	_, connExists := f.server.conns[f.execAddr]
	f.server.mu.RUnlock()
	if connExists {
		t.Errorf("connection at dynamic port %s was leaked after runtime crash", f.execAddr)
	}
}

// Transport error leaves status unchanged and requeues.
func TestModelReconciler_TransportErrorLeavesStatusUnchangedAndRequeues(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)

	f.agent.mu.Lock()
	f.agent.processStatus = &pb.ProcessStatus{
		Id:       "executor",
		Process:  "executor",
		State:    "running",
		Endpoint: f.agent.endpoint,
	}
	f.agent.mu.Unlock()

	f.exec.mu.Lock()
	f.exec.getLoadErr = status.Error(codes.Unavailable, "executor network unreachable")
	f.exec.mu.Unlock()

	f.reconciler.SetDesired(f.desired)

	initialStatus := f.reconciler.Status(f.instanceKey)
	if initialStatus.Phase != InstancePhaseNotLoaded {
		t.Fatalf("initial phase = %v, want %v", initialStatus.Phase, InstancePhaseNotLoaded)
	}

	if !f.reconciler.ProcessNext(ctx) {
		t.Fatal("ProcessNext returned false")
	}

	afterErrStatus := f.reconciler.Status(f.instanceKey)
	if afterErrStatus.Phase != initialStatus.Phase {
		t.Errorf("transport error changed phase: was %v, now %v", initialStatus.Phase, afterErrStatus.Phase)
	}

	f.exec.mu.Lock()
	f.exec.getLoadErr = nil
	f.exec.mu.Unlock()

	f.reconciler.Start(ctx)
	defer f.reconciler.Stop()

	for {
		current := f.reconciler.Status(f.instanceKey)
		if current.Phase == InstancePhasePassed {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatalf("timed out waiting for passed after transport recovery; last status: %v", current)
		case <-time.After(5 * time.Millisecond):
		}
	}
}

// Concurrent reconciles of the same instance do not overlap.
func TestModelReconciler_ConcurrentReconcilesDoNotOverlap(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)
	f.reconciler.SetDesired(f.desired)

	var inFlight atomic.Int32
	var overlapped atomic.Bool

	// Spawn 10 concurrent workers processing items from the queue.
	var wg sync.WaitGroup
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-ctx.Done():
					return
				default:
				}
				key, shutdown := f.reconciler.queue.Get()
				if shutdown {
					return
				}
				// Assert at most one worker processes this key at any time.
				if key == f.instanceKey {
					if c := inFlight.Add(1); c > 1 {
						overlapped.Store(true)
					}
					time.Sleep(1 * time.Millisecond)
					inFlight.Add(-1)
				}
				_ = f.reconciler.Reconcile(ctx, key)
				f.reconciler.queue.Done(key)

				if f.reconciler.Status(f.instanceKey).Phase == InstancePhasePassed {
					return
				}
			}
		}()
	}

	// Concurrently enqueue the key multiple times.
	for i := 0; i < 20; i++ {
		f.reconciler.Enqueue(f.instanceKey)
		time.Sleep(1 * time.Millisecond)
	}

	// Wait for instance to reach passed.
	for {
		if f.reconciler.Status(f.instanceKey).Phase == InstancePhasePassed {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatal("timed out waiting for passed under concurrent reconciliation")
		case <-time.After(2 * time.Millisecond):
		}
	}

	f.reconciler.Stop()
	wg.Wait()

	if overlapped.Load() {
		t.Error("concurrent workers overlapped on the same instance key")
	}
}

// In-progress loading polls without advancing exponential failure backoff.
func TestModelReconciler_InProgressLoadingDoesNotAdvanceBackoff(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)
	f.exec.mu.Lock()
	f.exec.state = pb.LoadState_LOAD_STATE_LOADING
	f.exec.mu.Unlock()

	f.reconciler.SetDesired(f.desired)

	if !f.reconciler.ProcessNext(ctx) {
		t.Fatal("ProcessNext returned false")
	}

	if failures := f.limiter.NumRequeues(f.instanceKey); failures != 0 {
		t.Errorf("NumRequeues = %d, want 0", failures)
	}

	if !f.reconciler.ProcessNext(ctx) {
		t.Fatal("ProcessNext returned false")
	}
	if failures := f.limiter.NumRequeues(f.instanceKey); failures != 0 {
		t.Errorf("NumRequeues after second loading check = %d, want 0", failures)
	}
}

// Periodic resync loop detects an unloaded instance and re-reconciles it.
func TestModelReconciler_PeriodicResyncDetectsUnloadedInstance(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)
	f.reconciler.resyncPeriod = 20 * time.Millisecond
	f.reconciler.Start(ctx)
	defer f.reconciler.Stop()

	f.reconciler.SetDesired(f.desired)

	for {
		if f.reconciler.Status(f.instanceKey).Phase == InstancePhasePassed {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatal("timed out waiting for initial passed")
		case <-time.After(5 * time.Millisecond):
		}
	}

	f.exec.mu.Lock()
	f.exec.unloaded = true
	loadsBefore := f.exec.loads
	f.exec.mu.Unlock()

	for {
		f.exec.mu.Lock()
		loads := f.exec.loads
		f.exec.mu.Unlock()
		if loads > loadsBefore && f.reconciler.Status(f.instanceKey).Phase == InstancePhasePassed {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatal("timed out waiting for periodic resync to reload unloaded instance")
		case <-time.After(5 * time.Millisecond):
		}
	}
}

// Agent process query failure is appended to executor error.
func TestModelReconciler_AgentQueryErrorAppended(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)
	f.agent.mu.Lock()
	f.agent.processStatus = &pb.ProcessStatus{
		Id:       "executor",
		Process:  "executor",
		State:    "running",
		Endpoint: f.agent.endpoint,
	}
	f.agent.getProcessErr = status.Error(codes.Unavailable, "agent process table unavailable")
	f.agent.failGetProcessAfter = 1
	f.agent.mu.Unlock()

	f.exec.mu.Lock()
	f.exec.getLoadErr = status.Error(codes.Unavailable, "executor connection dropped")
	f.exec.mu.Unlock()

	f.reconciler.SetDesired(f.desired)

	err := f.reconciler.Reconcile(ctx, f.instanceKey)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(err.Error(), "executor connection dropped") {
		t.Errorf("error %v does not contain executor error", err)
	}
	if !strings.Contains(err.Error(), "agent process table unavailable") {
		t.Errorf("error %v does not append agent query failure", err)
	}
}

func TestModelReconciler_StagePackagesBeforeLoad(t *testing.T) {
	planWithPkgs := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{
				{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_PACKAGE, PackageKey: strings.Repeat("a", 32)},
				{Name: "submod_1", Run: planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH},
				{Name: "submod_2", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: strings.Repeat("b", 32)},
			},
		}},
	}

	t.Run("missing_package_refuses_without_loading", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		f := newReconcilerFixture(t, nil)
		f.agent.stagePkgErrors = []error{status.Error(codes.FailedPrecondition, "missing package(s) [aaa]: build the plan's packages")}
		f.reconciler.Start(ctx)
		defer f.reconciler.Stop()

		d := f.desired
		d.Request = &pb.LoadModelRequest{ManifestJson: `{"model":"m"}`, PlanFile: planWithPkgs}
		gen := f.reconciler.SetDesired(d)
		st, err := f.reconciler.Wait(ctx, f.instanceKey, gen)
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if st.Phase != InstancePhaseRefused {
			t.Fatalf("phase = %v, want %v", st.Phase, InstancePhaseRefused)
		}
		if st.LastError == nil || !strings.Contains(st.LastError.Error(), "missing package(s)") {
			t.Errorf("LastError = %v, want missing package message", st.LastError)
		}
		if f.exec.loads != 0 {
			t.Errorf("LoadModel calls = %d, want 0", f.exec.loads)
		}
	})

	t.Run("store_failure_retries_then_loads", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		f := newReconcilerFixture(t, nil)
		f.agent.stagePkgErrors = []error{status.Error(codes.Unavailable, "store unreachable"), nil}
		f.reconciler.Start(ctx)
		defer f.reconciler.Stop()

		d := f.desired
		d.Request = &pb.LoadModelRequest{ManifestJson: `{"model":"m"}`, PlanFile: planWithPkgs}
		gen := f.reconciler.SetDesired(d)
		st, err := f.reconciler.Wait(ctx, f.instanceKey, gen)
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if st.Phase != InstancePhasePassed {
			t.Fatalf("phase = %v, want %v (lastErr=%v)", st.Phase, InstancePhasePassed, st.LastError)
		}
		f.agent.mu.Lock()
		calls := len(f.agent.stagePkgCalls)
		var gotKeys []string
		if calls > 0 {
			gotKeys = f.agent.stagePkgCalls[0].GetKeys()
		}
		f.agent.mu.Unlock()
		if calls != 2 {
			t.Errorf("StagePackages calls = %d, want 2 (1 transient error + 1 retry)", calls)
		}
		wantKeys := []string{strings.Repeat("a", 32), strings.Repeat("b", 32)}
		if len(gotKeys) != 2 || gotKeys[0] != wantKeys[0] || gotKeys[1] != wantKeys[1] {
			t.Errorf("StagePackages keys = %v, want %v", gotKeys, wantKeys)
		}
		if f.exec.loads != 1 {
			t.Errorf("LoadModel calls = %d, want 1", f.exec.loads)
		}
	})

	t.Run("speculative_plan_stages_target_and_draft_packages", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		f := newReconcilerFixture(t, nil)
		f.reconciler.Start(ctx)
		defer f.reconciler.Stop()

		verifyKey := strings.Repeat("c", 32)
		draftKey := strings.Repeat("d", 32)
		specPlan := &planpb.PlanFile{
			Speculation: &planpb.SpeculationPlan{
				Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
				Depth:         3,
				VerifyProgram: kernelplan.ProgramNameVerify,
				DraftProgram:  kernelplan.ProgramNameDraft,
			},
			Programs: []*planpb.Program{
				{
					Name:  kernelplan.ProgramNameVerify,
					Graph: "verify.pt2",
					Segments: []*planpb.Segment{
						{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: verifyKey},
					},
				},
				{
					Name:     kernelplan.ProgramNameDraft,
					Graph:    "decode.pt2",
					Model:    "org/draft",
					Artifact: "/tmp/draft",
					Segments: []*planpb.Segment{
						{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: draftKey},
					},
				},
			},
		}

		d := f.desired
		d.Model = "org/target"
		d.Request = &pb.LoadModelRequest{ManifestJson: `{"model":"org/target"}`, PlanFile: specPlan}
		gen := f.reconciler.SetDesired(d)
		st, err := f.reconciler.Wait(ctx, f.instanceKey, gen)
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if st.Phase != InstancePhasePassed {
			t.Fatalf("phase = %v, want %v (lastErr=%v)", st.Phase, InstancePhasePassed, st.LastError)
		}
		f.agent.mu.Lock()
		calls := append([]*pb.StagePackagesRequest(nil), f.agent.stagePkgCalls...)
		f.agent.mu.Unlock()
		if len(calls) != 2 {
			t.Fatalf("StagePackages calls = %d, want 2 (target + draft)", len(calls))
		}
		if calls[0].GetModel() != "org/target" || len(calls[0].GetKeys()) != 1 || calls[0].GetKeys()[0] != verifyKey {
			t.Errorf("target StagePackages = (%q, %v), want (%q, [%s])", calls[0].GetModel(), calls[0].GetKeys(), "org/target", verifyKey)
		}
		if calls[1].GetModel() != "org/draft" || len(calls[1].GetKeys()) != 1 || calls[1].GetKeys()[0] != draftKey {
			t.Errorf("draft StagePackages = (%q, %v), want (%q, [%s])", calls[1].GetModel(), calls[1].GetKeys(), "org/draft", draftKey)
		}
	})
}

func TestLocalAgentMode_LoadAndSessionWithoutKubernetes(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	fakeExec := &fakeExecutor{sessionID: "test-session"}
	execAddr := startExecutor(t, fakeExec)
	fakeAg := &fakeAgent{endpoint: execAddr}
	agentAddr := startAgent(t, fakeAg)

	srv := NewServer(nil, "", "", "")
	srv.UseLocalAgent(agentAddr)
	t.Cleanup(func() { _ = srv.Close() })

	planWithPkg := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{
				{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: strings.Repeat("d", 32)},
			},
		}},
	}
	manifest := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/local-model"},"files":{}}`
	peerCtx := peer.NewContext(ctx, &peer.Peer{Addr: &net.TCPAddr{IP: net.ParseIP("127.0.0.1"), Port: 42424}})

	if _, err := srv.LoadModel(peerCtx, &pb.LoadModelRequest{
		ManifestJson: manifest,
		PlanFile:     planWithPkg,
	}); err != nil {
		t.Fatalf("LoadModel in local agent mode: %v", err)
	}

	sess, err := srv.NewSession(peerCtx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("NewSession in local agent mode: %v", err)
	}
	if !strings.HasSuffix(sess.GetSessionId(), ":test-session") {
		t.Errorf("SessionId = %q, want suffix :test-session", sess.GetSessionId())
	}

	fakeAg.mu.Lock()
	startCalls := len(fakeAg.startCalls)
	stageCalls := len(fakeAg.stagePkgCalls)
	fakeAg.mu.Unlock()
	if startCalls == 0 {
		t.Errorf("expected local agent StartProcess to be called")
	}
	if stageCalls != 1 {
		t.Errorf("StagePackages calls = %d, want 1", stageCalls)
	}
}

func TestLocalAgentMode_EvictsPreviousModelOnSwitch(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	fakeExec := &fakeExecutor{}
	execAddr := startExecutor(t, fakeExec)
	fakeAg := &fakeAgent{endpoint: execAddr}
	agentAddr := startAgent(t, fakeAg)

	srv := NewServer(nil, "", "", "")
	srv.UseLocalAgent(agentAddr)
	t.Cleanup(func() { _ = srv.Close() })

	plan := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{
				{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH},
			},
		}},
	}
	manifestA := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/model-a"},"files":{}}`
	manifestB := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/model-b"},"files":{}}`
	peerA := peer.NewContext(ctx, &peer.Peer{Addr: &net.TCPAddr{IP: net.ParseIP("127.0.0.1"), Port: 41001}})
	peerB := peer.NewContext(ctx, &peer.Peer{Addr: &net.TCPAddr{IP: net.ParseIP("127.0.0.1"), Port: 41002}})

	if _, err := srv.LoadModel(peerA, &pb.LoadModelRequest{ManifestJson: manifestA, PlanFile: plan}); err != nil {
		t.Fatalf("LoadModel A: %v", err)
	}
	if _, err := srv.LoadModel(peerB, &pb.LoadModelRequest{ManifestJson: manifestB, PlanFile: plan}); err != nil {
		t.Fatalf("LoadModel B: %v", err)
	}

	if got := srv.InstanceStatus(artifactKey(manifestA)).Phase; got != InstancePhaseNotLoaded {
		t.Errorf("model A phase after loading B = %v, want %v", got, InstancePhaseNotLoaded)
	}
	if _, err := srv.NewSession(peerA, &pb.NewSessionRequest{}); status.Code(err) != codes.FailedPrecondition {
		t.Errorf("NewSession for evicted model A = %v (code %v), want FailedPrecondition", err, status.Code(err))
	}
	if _, err := srv.NewSession(peerB, &pb.NewSessionRequest{}); err != nil {
		t.Fatalf("NewSession for active model B: %v", err)
	}
	if _, err := srv.LoadModel(peerA, &pb.LoadModelRequest{ManifestJson: manifestA, PlanFile: plan}); err != nil {
		t.Fatalf("Reloading model A: %v", err)
	}
	fakeExec.mu.Lock()
	loads := fakeExec.loads
	lastModel := fakeExec.lastModel
	fakeExec.mu.Unlock()
	if loads != 3 || lastModel != "org/model-a" {
		t.Errorf("after A -> B -> A: loads=%d lastModel=%q, want 3 and org/model-a", loads, lastModel)
	}
}

func TestLocalAgentMode_RemoveExecutorKeepsSharedAgentConnOpen(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	ep1 := startExecutor(t, &fakeExecutor{})
	exec2 := &fakeExecutor{}
	ep2 := startExecutor(t, exec2)

	fakeAg := &fakeAgent{endpoint: ep1}
	agentAddr := startAgent(t, fakeAg)

	srv := NewServer(nil, "", "", "")
	srv.UseLocalAgent(agentAddr)
	t.Cleanup(func() { _ = srv.Close() })

	plan := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{
				{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: strings.Repeat("e", 32)},
			},
		}},
	}
	manifest := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/restart-model"},"files":{}}`
	key := artifactKey(manifest)

	if _, err := srv.LoadModel(ctx, &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: plan}); err != nil {
		t.Fatalf("initial LoadModel: %v", err)
	}

	// Simulate the executor restarting on a new port (ep2): GetProcess returns
	// NotFound so resolveEndpoint calls startRuntime -> RemoveExecutor(ep1), then
	// Reconcile immediately uses the same agentClient for StagePackages.
	fakeAg.mu.Lock()
	fakeAg.endpoint = ep2
	fakeAg.processStatus = nil
	fakeAg.mu.Unlock()

	plan2 := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{
				{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: strings.Repeat("f", 32)},
			},
		}},
	}
	gen := srv.reconciler.SetDesired(InstanceDesired{
		Key:   key,
		Model: "org/restart-model",
		Request: &pb.LoadModelRequest{
			ManifestJson: manifest,
			PlanFile:     plan2,
		},
	})
	st, err := srv.reconciler.Wait(ctx, key, gen)
	if err != nil {
		t.Fatalf("Wait after executor port change: %v", err)
	}
	if st.Phase != InstancePhasePassed {
		t.Fatalf("phase after port change = %v (lastErr=%v), want Passed", st.Phase, st.LastError)
	}
	exec2.mu.Lock()
	loads2 := exec2.loads
	exec2.mu.Unlock()
	if loads2 != 1 {
		t.Errorf("new executor loads = %d, want 1", loads2)
	}
	fakeAg.mu.Lock()
	stageCalls := len(fakeAg.stagePkgCalls)
	fakeAg.mu.Unlock()
	if stageCalls != 2 {
		t.Errorf("StagePackages calls = %d, want 2 (agent conn stayed open across RemoveExecutor)", stageCalls)
	}
}
