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
	"errors"
	"fmt"
	"net"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/dynamic"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	k8sv1alpha1 "github.com/gke-labs/generation-ai/vxpu/pkg/apis/vxpu/v1alpha1"
)

func newFakeWorkerSessionDynamicClient(objects ...runtime.Object) *dynamicfake.FakeDynamicClient {
	return dynamicfake.NewSimpleDynamicClientWithCustomListKinds(
		runtime.NewScheme(),
		map[schema.GroupVersionResource]string{
			k8sv1alpha1.WorkerSessionGVR: "WorkerSessionList",
		},
		objects...,
	)
}

func newRunningWorkerPodClientset(podIP string) *fake.Clientset {
	clientset := fake.NewSimpleClientset()
	clientset.PrependReactor("create", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		pod := action.(k8stesting.CreateAction).GetObject().(*corev1.Pod)
		pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: podIP}
		return false, nil, nil
	})
	return clientset
}

func TestWorkerSessions_RestartRecovery(t *testing.T) {
	ctx := t.Context()
	const namespace = "test-ns"
	const podIP = "10.244.2.50"

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentSrv := &workerTestAgent{endpoint: workerAddr}

	clientset := newRunningWorkerPodClientset(podIP)
	dynClient := newFakeWorkerSessionDynamicClient()
	store := newWorkerSessionStore(dynClient, namespace)

	// Router 1 creates a session and uploads two tensors.
	router1 := NewServer(clientset, namespace, "test-image", "nvidia-l4")
	router1.agentDialer = fakeAgentDialer(t, agentSrv)
	router1.UseWorkerSessionClient(dynClient)
	if err := router1.ReloadWorkerSessions(ctx); err != nil {
		t.Fatalf("router1.ReloadWorkerSessions: %v", err)
	}
	client1 := startRouterGRPC(t, router1)

	sessResp, err := client1.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sessResp.GetSessionId()

	putA, err := client1.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sid, Shape: []int64{2}, Dtype: "float32", Data: encodeFloat32Slice([]float32{2.5, 4.0}),
	})
	if err != nil {
		t.Fatalf("PutTensor(A): %v", err)
	}
	putB, err := client1.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sid, Shape: []int64{2}, Dtype: "float32", Data: encodeFloat32Slice([]float32{1.5, 6.0}),
	})
	if err != nil {
		t.Fatalf("PutTensor(B): %v", err)
	}

	// Verify the WorkerSession CR was persisted with metadata and Active status.
	cr, err := store.Get(ctx, sid)
	if err != nil {
		t.Fatalf("expected WorkerSession CR for %q: %v", sid, err)
	}
	if cr.Spec.SessionID != sid || cr.Spec.Endpoint != workerAddr || cr.Spec.AgentHost != podIP || cr.Spec.PodName != "vxpu-executor-worker" || cr.Spec.Device != "cuda:0" {
		t.Fatalf("unexpected WorkerSession Spec: %+v", cr.Spec)
	}
	if cr.Status.Phase != k8sv1alpha1.WorkerSessionPhaseActive || cr.Status.CreatedAt == nil || cr.Status.LastUsedAt == nil || cr.Status.ExpiresAt == nil {
		t.Fatalf("unexpected WorkerSession Status: %+v", cr.Status)
	}

	// Simulate router restart: close Router 1 and start a fresh Router 2 against the same cluster state.
	if err := router1.Close(); err != nil {
		t.Fatalf("router1.Close: %v", err)
	}

	router2 := NewServer(clientset, namespace, "test-image", "nvidia-l4")
	router2.agentDialer = fakeAgentDialer(t, agentSrv)
	router2.UseWorkerSessionClient(dynClient)
	if err := router2.ReloadWorkerSessions(ctx); err != nil {
		t.Fatalf("router2.ReloadWorkerSessions: %v", err)
	}
	client2 := startRouterGRPC(t, router2)

	// Router 2 must route RunOp and GetTensor using the pre-restart tensors without CreateSession.
	opResp, err := client2.RunOp(ctx, &pb.RunOpRequest{
		SessionId: sid,
		Op:        "aten.add.Tensor",
		Args: []*pb.OpArg{
			{Kind: &pb.OpArg_TensorHandle{TensorHandle: putA.GetTensor().GetHandle()}},
			{Kind: &pb.OpArg_TensorHandle{TensorHandle: putB.GetTensor().GetHandle()}},
		},
	})
	if err != nil {
		t.Fatalf("RunOp after router restart: %v", err)
	}
	got, err := client2.GetTensor(ctx, &pb.GetTensorRequest{
		SessionId: sid,
		Handle:    opResp.GetResult().GetTensor().GetHandle(),
	})
	if err != nil {
		t.Fatalf("GetTensor after router restart: %v", err)
	}
	vals := decodeFloat32Slice(got.GetData())
	if len(vals) != 2 || vals[0] != 4.0 || vals[1] != 10.0 {
		t.Fatalf("GetTensor vals after restart = %v, want [4 10]", vals)
	}

	// CloseSession on Router 2 frees backend tensors and deletes the CR.
	closeResp, err := client2.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid})
	if err != nil || closeResp.GetFreedTensors() != 3 {
		t.Fatalf("CloseSession after restart = (%+v, %v), want (freed=3, nil)", closeResp, err)
	}
	if _, err := store.Get(ctx, sid); !apierrors.IsNotFound(err) {
		t.Fatalf("expected WorkerSession CR to be deleted after CloseSession, got err=%v", err)
	}

	// A third router startup must not resurrect the closed session.
	router3 := NewServer(clientset, namespace, "test-image", "nvidia-l4")
	router3.UseWorkerSessionClient(dynClient)
	if err := router3.ReloadWorkerSessions(ctx); err != nil {
		t.Fatalf("router3.ReloadWorkerSessions: %v", err)
	}
	client3 := startRouterGRPC(t, router3)
	if _, err := client3.PutTensor(ctx, &pb.PutTensorRequest{SessionId: sid}); status.Code(err) != codes.NotFound {
		t.Fatalf("PutTensor for closed session on router3 code = %v, want NotFound", status.Code(err))
	}
}

func TestWorkerSessions_ReconcileAndPrune(t *testing.T) {
	ctx := t.Context()
	const namespace = "test-ns"
	const podIP = "10.244.3.10"

	worker1 := newFakeTensorWorker()
	addr1 := startFakeWorkerServer(t, worker1)
	worker2 := newFakeTensorWorker()
	worker2.nextSessID = 100
	addr2 := startFakeWorkerServer(t, worker2)

	agentSrv := &workerTestAgent{endpoint: addr1}
	clientset := newRunningWorkerPodClientset(podIP)

	var clockMu sync.Mutex
	now := time.Date(2026, 12, 14, 12, 0, 0, 0, time.UTC)
	getNow := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return now
	}
	advance := func(d time.Duration) {
		clockMu.Lock()
		now = now.Add(d)
		clockMu.Unlock()
	}

	// Pre-seed a Closed CR and an Expired CR to verify startup reconciliation prunes both.
	t0 := metav1.NewTime(now.Add(-10 * time.Minute))
	dynClient := newFakeWorkerSessionDynamicClient()
	store := newWorkerSessionStore(dynClient, namespace)
	for _, seed := range []struct {
		id    string
		phase k8sv1alpha1.WorkerSessionPhase
	}{
		{"closed-sess", k8sv1alpha1.WorkerSessionPhaseClosed},
		{"expired-sess", k8sv1alpha1.WorkerSessionPhaseExpired},
	} {
		created, err := store.Create(ctx, &k8sv1alpha1.WorkerSession{
			ObjectMeta: metav1.ObjectMeta{
				Name:      workerSessionObjectName(seed.id),
				Namespace: namespace,
			},
			Spec: k8sv1alpha1.WorkerSessionSpec{
				SessionID: seed.id,
				Endpoint:  addr1,
				AgentHost: podIP,
			},
		})
		if err != nil {
			t.Fatalf("seeding %s: %v", seed.id, err)
		}
		created.Status = k8sv1alpha1.WorkerSessionStatus{
			Phase:      seed.phase,
			CreatedAt:  &t0,
			LastUsedAt: &t0,
		}
		if _, err := store.UpdateStatus(ctx, created); err != nil {
			t.Fatalf("updating status for %s: %v", seed.id, err)
		}
	}

	srv := NewServer(clientset, namespace, "test-image", "")
	srv.agentDialer = fakeAgentDialer(t, agentSrv)
	srv.workerSessionNow = getNow
	srv.workerSessionKeepAlive = 5 * time.Minute
	srv.workerSessionTouchFlushInterval = 1 * time.Minute
	srv.workerSessionReconcileInterval = time.Hour
	srv.UseWorkerSessionClient(dynClient)
	if err := srv.ReloadWorkerSessions(ctx); err != nil {
		t.Fatalf("ReloadWorkerSessions: %v", err)
	}
	client := startRouterGRPC(t, srv)

	// Closed and Expired CRs must be pruned on initial reconcile.
	for _, id := range []string{"closed-sess", "expired-sess"} {
		if _, ok := srv.workerSessions.Get(id); ok {
			t.Errorf("session %q should not be loaded in memory", id)
		}
		if _, err := store.Get(ctx, id); !apierrors.IsNotFound(err) {
			t.Errorf("session %q should have been pruned from CRD store, got err=%v", id, err)
		}
	}

	// 1. Touch activity extends LastUsedAt/ExpiresAt on reconcile, then idle expiry prunes the session.
	sess1, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession(1): %v", err)
	}
	advance(2 * time.Minute)
	if _, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sess1.GetSessionId(), Shape: []int64{1}, Dtype: "float32", Data: encodeFloat32Slice([]float32{7}),
	}); err != nil {
		t.Fatalf("PutTensor(1): %v", err)
	}
	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions(touch): %v", err)
	}
	cr1, err := store.Get(ctx, sess1.GetSessionId())
	if err != nil {
		t.Fatalf("Get(sess1) after touch reconcile: %v", err)
	}
	if !cr1.Status.LastUsedAt.Time.Equal(getNow()) {
		t.Errorf("LastUsedAt = %v, want %v", cr1.Status.LastUsedAt.Time, getNow())
	}

	advance(6 * time.Minute)
	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions(expire): %v", err)
	}
	if _, ok := srv.workerSessions.Get(sess1.GetSessionId()); ok {
		t.Errorf("expired session %q still in memory", sess1.GetSessionId())
	}
	if _, err := store.Get(ctx, sess1.GetSessionId()); !apierrors.IsNotFound(err) {
		t.Errorf("expired session %q should be pruned from CRD store, got err=%v", sess1.GetSessionId(), err)
	}

	// 2. Worker endpoint change prunes old session's CR while keeping the new session's CR.
	sessOld, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession(old): %v", err)
	}
	agentSrv.setEndpoint(addr2)
	sessNew, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession(new): %v", err)
	}
	if _, err := store.Get(ctx, sessOld.GetSessionId()); !apierrors.IsNotFound(err) {
		t.Errorf("old endpoint session %q should be deleted from CRD store, got err=%v", sessOld.GetSessionId(), err)
	}
	if _, err := store.Get(ctx, sessNew.GetSessionId()); err != nil {
		t.Errorf("new endpoint session %q missing from CRD store: %v", sessNew.GetSessionId(), err)
	}

	// 3. Deleting the backing worker pod prunes sessions bound to that pod on reconcile.
	if ep := srv.currentWorkerEndpoint(podIP); ep != addr2 {
		t.Fatalf("workerEndpoints[%s] = %q before pod deletion, want %q", podIP, ep, addr2)
	}
	if err := clientset.CoreV1().Pods(namespace).Delete(ctx, "vxpu-executor-worker", metav1.DeleteOptions{}); err != nil {
		t.Fatalf("deleting worker pod: %v", err)
	}
	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions(pod deleted): %v", err)
	}
	if _, ok := srv.workerSessions.Get(sessNew.GetSessionId()); ok {
		t.Errorf("session %q bound to deleted pod still in memory", sessNew.GetSessionId())
	}
	if _, err := store.Get(ctx, sessNew.GetSessionId()); !apierrors.IsNotFound(err) {
		t.Errorf("session %q bound to deleted pod should be pruned from CRD store, got err=%v", sessNew.GetSessionId(), err)
	}
	if ep := srv.currentWorkerEndpoint(podIP); ep != "" {
		t.Errorf("workerEndpoints[%s] = %q after pod deletion, want empty", podIP, ep)
	}
}

func TestWorkerEndpoints_PruneStalePodIPs(t *testing.T) {
	ctx := t.Context()
	const namespace = "test-ns"

	worker1 := newFakeTensorWorker()
	addr1 := startFakeWorkerServer(t, worker1)
	worker2 := newFakeTensorWorker()
	addr2 := startFakeWorkerServer(t, worker2)

	clientset := fake.NewSimpleClientset(&corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "vxpu-executor-worker", Namespace: namespace},
		Status:     corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.10"},
	})
	var failPodGet atomic.Bool
	clientset.PrependReactor("get", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		if failPodGet.Load() {
			return true, nil, errors.New("transient apiserver error")
		}
		return false, nil, nil
	})

	dynClient := newFakeWorkerSessionDynamicClient()
	srv := NewServer(clientset, namespace, "test-image", "")
	t.Cleanup(func() { _ = srv.Close() })
	srv.workerSessionReconcileInterval = time.Hour
	srv.UseWorkerSessionClient(dynClient)
	srv.recordWorkerEndpoint(ctx, "10.0.0.10", addr1, "")

	// 1. Transient Kubernetes pod lookup errors must not drop the tracked endpoint.
	failPodGet.Store(true)
	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions(transient pod error): %v", err)
	}
	if got := srv.currentWorkerEndpoint("10.0.0.10"); got != addr1 {
		t.Fatalf("workerEndpoints[10.0.0.10] = %q after transient error, want %q", got, addr1)
	}
	failPodGet.Store(false)

	// 2. When the idle worker pod moves to a new IP, reconciliation drops the old IP
	// while keeping the live pod IP (and preserving singlePodFallback).
	pod, err := clientset.CoreV1().Pods(namespace).Get(ctx, "vxpu-executor-worker", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get worker pod: %v", err)
	}
	pod.Status.PodIP = "10.0.0.20"
	if _, err := clientset.CoreV1().Pods(namespace).UpdateStatus(ctx, pod, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("update worker pod IP: %v", err)
	}
	srv.recordWorkerEndpoint(ctx, "10.0.0.20", addr2, "")
	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions(IP changed): %v", err)
	}
	if got := srv.currentWorkerEndpoint("10.0.0.10"); got != "" {
		t.Fatalf("stale workerEndpoints[10.0.0.10] = %q, want empty", got)
	}
	workers := srv.RouterStatus().GetWorkers()
	if len(workers) != 1 || workers[0].GetEndpoint() != addr2 || workers[0].GetPodName() != "vxpu-executor-worker" {
		t.Fatalf("RouterStatus.Workers after IP change = %+v, want single live worker %q with pod name vxpu-executor-worker", workers, addr2)
	}

	// 3. Deleting an idle worker pod outside the router prunes its endpoint on reconcile.
	if err := clientset.CoreV1().Pods(namespace).Delete(ctx, "vxpu-executor-worker", metav1.DeleteOptions{}); err != nil {
		t.Fatalf("delete worker pod: %v", err)
	}
	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions(idle pod deleted): %v", err)
	}
	if got := srv.currentWorkerEndpoint("10.0.0.20"); got != "" {
		t.Fatalf("deleted idle pod workerEndpoints[10.0.0.20] = %q, want empty", got)
	}

	// 4. Recreating a failed pod via getOrStartPodWithRuntime drops the old pod IP immediately.
	if _, err := clientset.CoreV1().Pods(namespace).Create(ctx, &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "vxpu-executor-worker", Namespace: namespace},
		Status:     corev1.PodStatus{Phase: corev1.PodFailed, PodIP: "10.0.0.30"},
	}, metav1.CreateOptions{}); err != nil {
		t.Fatalf("create failed worker pod: %v", err)
	}
	srv.recordWorkerEndpoint(ctx, "10.0.0.30", addr1, "")
	now := time.Now()
	srv.workerSessions.Put("sess-dead", newWorkerSession(addr1, "10.0.0.30", "vxpu-executor-worker", "cpu", time.Hour, now, now))
	placement := PlanPlacement(srv.accelerator, 0)
	recreateCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
	defer cancel()
	_, _ = srv.getOrStartPodsWithRuntime(recreateCtx, workerPodID, &placement, "test-image")
	if got := srv.currentWorkerEndpoint("10.0.0.30"); got != "" {
		t.Fatalf("recreated pod workerEndpoints[10.0.0.30] = %q, want empty", got)
	}
	if _, ok := srv.workerSessions.Get("sess-dead"); ok {
		t.Fatalf("dead session on recreated pod still tracked in workerSessions")
	}
}

func TestWorkerEndpoints_PrunePreservesLiveModelServingExecutor(t *testing.T) {
	ctx := t.Context()
	const namespace = "test-ns"

	execSrv := newFakeTensorWorker()
	execAddr := startFakeWorkerServer(t, execSrv)
	agentAddr := startWorkerTestAgent(t, &workerTestAgent{endpoint: execAddr})
	agentHost, agentPortStr, err := net.SplitHostPort(agentAddr)
	if err != nil {
		t.Fatalf("SplitHostPort(%q): %v", agentAddr, err)
	}
	var agentPort int
	if _, err := fmt.Sscanf(agentPortStr, "%d", &agentPort); err != nil {
		t.Fatalf("parse agent port %q: %v", agentPortStr, err)
	}

	// Only a model-serving pod exists; vxpu-executor-worker is absent.
	clientset := fake.NewSimpleClientset(&corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "vxpu-executor-model1", Namespace: namespace},
		Status:     corev1.PodStatus{Phase: corev1.PodRunning, PodIP: agentHost},
	})
	dynClient := newFakeWorkerSessionDynamicClient()
	srv := NewServer(clientset, namespace, "test-image", "")
	t.Cleanup(func() { _ = srv.Close() })
	srv.agentPort = agentPort
	srv.workerSessionReconcileInterval = time.Hour
	srv.UseWorkerSessionClient(dynClient)

	ep, err := srv.startRuntime(ctx, agentHost)
	if err != nil {
		t.Fatalf("startRuntime: %v", err)
	}
	if ep != execAddr {
		t.Fatalf("startRuntime endpoint = %q, want %q", ep, execAddr)
	}
	connBefore, err := srv.executorConn(ep)
	if err != nil {
		t.Fatalf("executorConn: %v", err)
	}

	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions: %v", err)
	}

	srv.mu.RLock()
	connAfter := srv.conns[ep]
	srv.mu.RUnlock()
	if connAfter != connBefore {
		t.Fatal("reconcileWorkerSessions dropped or closed live model-serving executor connection")
	}
	if _, err := pb.NewTensorWorkerClient(connAfter).GetWorkerStatus(ctx, &pb.GetWorkerStatusRequest{}); err != nil {
		t.Fatalf("live serving connection failed after reconcileWorkerSessions: %v", err)
	}
	if workers := srv.RouterStatus().GetWorkers(); len(workers) != 0 {
		t.Fatalf("RouterStatus.Workers = %+v, want empty (model pod must not be mislabeled as vxpu-executor-worker)", workers)
	}
}

func TestWorkerSessions_LocalAgentInMemory(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startWorkerTestAgent(t, &workerTestAgent{endpoint: workerAddr})

	dynClient := newFakeWorkerSessionDynamicClient()
	srv := NewServer(nil, "", "", "")
	srv.UseLocalAgent(agentAddr)
	srv.UseWorkerSessionClient(dynClient)
	if err := srv.ReloadWorkerSessions(ctx); err != nil {
		t.Fatalf("ReloadWorkerSessions in local-agent mode: %v", err)
	}
	client := startRouterGRPC(t, srv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cpu"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	if len(dynClient.Actions()) != 0 {
		t.Fatalf("local --agent mode must not contact Kubernetes dynamic client, got actions: %v", dynClient.Actions())
	}
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sess.GetSessionId()}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}
}

func TestWorkerSessionObjectName(t *testing.T) {
	if got := workerSessionObjectName("a1b2c3d4e5f6"); got != "ws-a1b2c3d4e5f6" {
		t.Errorf("workerSessionObjectName(hex) = %q, want ws-a1b2c3d4e5f6", got)
	}
	hashed := workerSessionObjectName("Upper_Case/Session")
	if !isValidDNS1123Label(hashed) || len(hashed) > 63 {
		t.Errorf("workerSessionObjectName(invalid chars) = %q, want valid DNS-1123 label", hashed)
	}
	if again := workerSessionObjectName("Upper_Case/Session"); again != hashed {
		t.Errorf("workerSessionObjectName not deterministic: %q != %q", again, hashed)
	}
}

func TestWorkerSessions_PendingDeleteNoResurrection(t *testing.T) {
	ctx := t.Context()
	const namespace = "test-ns"
	const podIP = "10.244.4.10"

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentSrv := &workerTestAgent{endpoint: workerAddr}

	clientset := newRunningWorkerPodClientset(podIP)
	dynClient := newFakeWorkerSessionDynamicClient()
	var failDelete atomic.Bool
	dynClient.PrependReactor("delete", "workersessions", func(k8stesting.Action) (bool, runtime.Object, error) {
		if failDelete.Load() {
			return true, nil, errors.New("transient apiserver error")
		}
		return false, nil, nil
	})

	srv := NewServer(clientset, namespace, "test-image", "")
	srv.agentDialer = fakeAgentDialer(t, agentSrv)
	srv.workerSessionReconcileInterval = time.Hour
	srv.UseWorkerSessionClient(dynClient)
	if err := srv.ReloadWorkerSessions(ctx); err != nil {
		t.Fatalf("ReloadWorkerSessions: %v", err)
	}
	client := startRouterGRPC(t, srv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()

	// Fail deletes transiently so CloseSession records a pending delete while the CR stays in etcd.
	failDelete.Store(true)
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}
	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions(while delete failing): %v", err)
	}
	if _, ok := srv.workerSessions.Get(sid); ok {
		t.Fatalf("pending-delete session %q was resurrected by reconcileWorkerSessions", sid)
	}
	if _, err := client.PutTensor(ctx, &pb.PutTensorRequest{SessionId: sid}); status.Code(err) != codes.NotFound {
		t.Fatalf("PutTensor for pending-delete session code = %v, want NotFound", status.Code(err))
	}

	// Once deletes succeed again, the next reconcile drains the pending delete.
	failDelete.Store(false)
	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions(after delete recovered): %v", err)
	}
	store := newWorkerSessionStore(dynClient, namespace)
	if _, err := store.Get(ctx, sid); !apierrors.IsNotFound(err) {
		t.Fatalf("expected CR for %q to be deleted once transient error cleared, got err=%v", sid, err)
	}
}

func TestWorkerSessions_ReplaceStaleSpecOnAlreadyExists(t *testing.T) {
	ctx := t.Context()
	const namespace = "test-ns"
	const podIP = "10.244.4.20"

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentSrv := &workerTestAgent{endpoint: workerAddr}

	clientset := newRunningWorkerPodClientset(podIP)
	dynClient := newFakeWorkerSessionDynamicClient()
	store := newWorkerSessionStore(dynClient, namespace)

	// Pre-seed a stale CR for "sess-1" pointing to an old endpoint.
	if _, err := store.Create(ctx, &k8sv1alpha1.WorkerSession{
		ObjectMeta: metav1.ObjectMeta{
			Name:      workerSessionObjectName("sess-1"),
			Namespace: namespace,
		},
		Spec: k8sv1alpha1.WorkerSessionSpec{
			SessionID: "sess-1",
			Endpoint:  "10.244.4.99:9999",
			AgentHost: "10.244.4.99",
			PodName:   "vxpu-executor-worker",
		},
	}); err != nil {
		t.Fatalf("seeding stale CR: %v", err)
	}

	srv := NewServer(clientset, namespace, "test-image", "")
	srv.agentDialer = fakeAgentDialer(t, agentSrv)
	srv.workerSessionReconcileInterval = time.Hour
	// Attach store directly without running startup prune so the stale CR is present on CreateSession.
	srv.workerSessionStore = store
	client := startRouterGRPC(t, srv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	if sess.GetSessionId() != "sess-1" {
		t.Fatalf("session_id = %q, want sess-1", sess.GetSessionId())
	}

	got, err := store.Get(ctx, "sess-1")
	if err != nil {
		t.Fatalf("Get(sess-1): %v", err)
	}
	if got.Spec.Endpoint != workerAddr || got.Spec.AgentHost != podIP {
		t.Fatalf("stale WorkerSession Spec was not replaced: got %+v, want endpoint=%s agent=%s", got.Spec, workerAddr, podIP)
	}
}

type listHookDynamicClient struct {
	dynamic.Interface
	onList func() (*unstructured.UnstructuredList, bool)
}

func (c *listHookDynamicClient) Resource(gvr schema.GroupVersionResource) dynamic.NamespaceableResourceInterface {
	return &listHookNamespaceable{
		NamespaceableResourceInterface: c.Interface.Resource(gvr),
		onList:                         c.onList,
	}
}

type listHookNamespaceable struct {
	dynamic.NamespaceableResourceInterface
	onList func() (*unstructured.UnstructuredList, bool)
}

func (n *listHookNamespaceable) Namespace(ns string) dynamic.ResourceInterface {
	return &listHookResource{
		ResourceInterface: n.NamespaceableResourceInterface.Namespace(ns),
		onList:            n.onList,
	}
}

type listHookResource struct {
	dynamic.ResourceInterface
	onList func() (*unstructured.UnstructuredList, bool)
}

func (r *listHookResource) List(ctx context.Context, opts metav1.ListOptions) (*unstructured.UnstructuredList, error) {
	if out, ok := r.onList(); ok {
		return out, nil
	}
	return r.ResourceInterface.List(ctx, opts)
}

func TestWorkerSessions_ConcurrentCreateNotEvictedByReconcile(t *testing.T) {
	ctx := t.Context()
	const namespace = "test-ns"
	const podIP = "10.244.4.30"

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentSrv := &workerTestAgent{endpoint: workerAddr}

	clientset := newRunningWorkerPodClientset(podIP)
	baseDyn := newFakeWorkerSessionDynamicClient()

	// Simulate List observing an empty namespace before CreateSession finishes persisting and caching.
	listStarted := make(chan struct{})
	resumeReconcile := make(chan struct{})
	var interceptOnce sync.Once
	var interceptActive atomic.Bool
	dynClient := &listHookDynamicClient{
		Interface: baseDyn,
		onList: func() (*unstructured.UnstructuredList, bool) {
			if !interceptActive.Load() {
				return nil, false
			}
			handled := false
			interceptOnce.Do(func() {
				handled = true
				close(listStarted)
				<-resumeReconcile
			})
			if handled {
				return &unstructured.UnstructuredList{}, true
			}
			return nil, false
		},
	}

	srv := NewServer(clientset, namespace, "test-image", "")
	srv.agentDialer = fakeAgentDialer(t, agentSrv)
	srv.workerSessionReconcileInterval = time.Hour
	srv.UseWorkerSessionClient(dynClient)
	if err := srv.ReloadWorkerSessions(ctx); err != nil {
		t.Fatalf("ReloadWorkerSessions: %v", err)
	}
	client := startRouterGRPC(t, srv)

	interceptActive.Store(true)
	reconcileDone := make(chan error, 1)
	go func() {
		reconcileDone <- srv.reconcileWorkerSessions(ctx)
	}()
	<-listStarted

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		close(resumeReconcile)
		t.Fatalf("CreateSession: %v", err)
	}
	close(resumeReconcile)
	if err := <-reconcileDone; err != nil {
		t.Fatalf("reconcileWorkerSessions: %v", err)
	}
	if _, ok := srv.workerSessions.Get(sess.GetSessionId()); !ok {
		t.Fatalf("newly created session %q was evicted by overlapping reconcileWorkerSessions", sess.GetSessionId())
	}
}
