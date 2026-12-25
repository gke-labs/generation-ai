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
	"fmt"
	"net"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type multiPodWorkerHarness struct {
	t         *testing.T
	clientset *fake.Clientset

	mu        sync.Mutex
	nextOctet int
	byPodName map[string]*podWorkerInstance
	byPodIP   map[string]*podWorkerInstance
	configure func(podName string, w *fakeTensorWorker)
}

type podWorkerInstance struct {
	podName   string
	podIP     string
	worker    *fakeTensorWorker
	addr      string
	agent     *fakeAgent
	agentAddr string
}

func newMultiPodWorkerHarness(t *testing.T, configure func(podName string, w *fakeTensorWorker)) *multiPodWorkerHarness {
	t.Helper()
	h := &multiPodWorkerHarness{
		t:         t,
		clientset: fake.NewSimpleClientset(),
		nextOctet: 10,
		byPodName: make(map[string]*podWorkerInstance),
		byPodIP:   make(map[string]*podWorkerInstance),
		configure: configure,
	}
	h.clientset.PrependReactor("create", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		pod := action.(k8stesting.CreateAction).GetObject().(*corev1.Pod)
		inst := h.ensurePodInstance(pod.Name)
		pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: inst.podIP}
		return false, nil, nil
	})
	return h
}

func (h *multiPodWorkerHarness) ensurePodInstance(podName string) *podWorkerInstance {
	h.mu.Lock()
	defer h.mu.Unlock()
	if inst, ok := h.byPodName[podName]; ok {
		return inst
	}
	w := newFakeTensorWorker()
	w.sessionPrefix = podName
	if h.configure != nil {
		h.configure(podName, w)
	}
	addr := startFakeWorkerServer(h.t, w)
	ag := &fakeAgent{endpoint: addr}
	agentAddr := startAgent(h.t, ag)
	podIP := fmt.Sprintf("10.244.9.%d", h.nextOctet)
	h.nextOctet++
	inst := &podWorkerInstance{podName: podName, podIP: podIP, worker: w, addr: addr, agent: ag, agentAddr: agentAddr}
	h.byPodName[podName] = inst
	h.byPodIP[podIP] = inst
	return inst
}

func (h *multiPodWorkerHarness) dialer(addr string) (*grpc.ClientConn, error) {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		host = addr
	}
	h.mu.Lock()
	inst := h.byPodIP[host]
	h.mu.Unlock()
	if inst == nil {
		return nil, fmt.Errorf("unknown fake worker pod host %q", host)
	}
	return grpc.NewClient(inst.agentAddr, grpc.WithTransportCredentials(insecure.NewCredentials()))
}

func (h *multiPodWorkerHarness) instance(podName string) *podWorkerInstance {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.byPodName[podName]
}

func TestWorkerMultiplex_PackSpillCloseAndCap(t *testing.T) {
	ctx := t.Context()
	h := newMultiPodWorkerHarness(t, nil)

	srv := NewServer(h.clientset, "test-ns", "test-image", "nvidia-l4")
	srv.agentDialer = h.dialer
	if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 2, MaxPods: 2}); err != nil {
		t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
	}
	client := startRouterGRPC(t, srv)

	podOf := func(sid string) string {
		sess, ok := srv.workerSessions.Get(sid)
		if !ok {
			t.Fatalf("session %q missing from workerSessions", sid)
		}
		return sess.podName
	}

	s1, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if err != nil {
		t.Fatalf("CreateSession(1): %v", err)
	}
	s2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession(2): %v", err)
	}
	if podOf(s1.GetSessionId()) != "vxpu-executor-worker" || podOf(s2.GetSessionId()) != "vxpu-executor-worker" {
		t.Fatalf("sessions 1,2 pods = (%q, %q), want vxpu-executor-worker", podOf(s1.GetSessionId()), podOf(s2.GetSessionId()))
	}

	s3, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if err != nil {
		t.Fatalf("CreateSession(3): %v", err)
	}
	s4, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if err != nil {
		t.Fatalf("CreateSession(4): %v", err)
	}
	if podOf(s3.GetSessionId()) != "vxpu-executor-worker-p1" || podOf(s4.GetSessionId()) != "vxpu-executor-worker-p1" {
		t.Fatalf("sessions 3,4 pods = (%q, %q), want vxpu-executor-worker-p1", podOf(s3.GetSessionId()), podOf(s4.GetSessionId()))
	}

	if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"}); status.Code(err) != codes.ResourceExhausted {
		t.Fatalf("CreateSession(5) code = %v, want ResourceExhausted", status.Code(err))
	}

	// Closing session 1 frees capacity on vxpu-executor-worker so a new session reuses it.
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: s1.GetSessionId()}); err != nil {
		t.Fatalf("CloseSession(1): %v", err)
	}
	s5, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if err != nil {
		t.Fatalf("CreateSession(after close): %v", err)
	}
	if got := podOf(s5.GetSessionId()); got != "vxpu-executor-worker" {
		t.Fatalf("session after close placed on %q, want vxpu-executor-worker", got)
	}
}

func TestWorkerMultiplex_MemoryOvercommitAndReferenceFallback(t *testing.T) {
	ctx := t.Context()
	const mib = int64(1024 * 1024)
	budget := 100 * mib

	h := newMultiPodWorkerHarness(t, func(_ string, w *fakeTensorWorker) {
		w.statusResp = &pb.GetWorkerStatusResponse{
			Device:         "cuda:0",
			ActiveSessions: 1,
			Tiers:          []*pb.MemoryTierInfo{{Tier: pb.MemoryTier_MEMORY_TIER_DEVICE, UsedBytes: 10 * mib, BudgetBytes: &budget}},
		}
	})
	srv := NewServer(h.clientset, "test-ns", "test-image", "nvidia-l4")
	srv.agentDialer = h.dialer
	if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 4, MemoryOvercommitRatio: 1.5}); err != nil {
		t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
	}
	client := startRouterGRPC(t, srv)

	s1, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if err != nil {
		t.Fatalf("CreateSession(1): %v", err)
	}
	w0 := h.instance("vxpu-executor-worker").worker
	w0.mu.Lock()
	w0.statusResp = &pb.GetWorkerStatusResponse{
		Device: "cuda:0", ActiveSessions: 1,
		Tiers: []*pb.MemoryTierInfo{
			{Tier: pb.MemoryTier_MEMORY_TIER_DEVICE, UsedBytes: 80 * mib, BudgetBytes: &budget},
			{Tier: pb.MemoryTier_MEMORY_TIER_HOST, UsedBytes: 50 * mib},
			{Tier: pb.MemoryTier_MEMORY_TIER_DISK, UsedBytes: 30 * mib},
		},
	}
	w0.mu.Unlock()

	s2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if err != nil {
		t.Fatalf("CreateSession(2): %v", err)
	}
	s3, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if err != nil {
		t.Fatalf("CreateSession(3): %v", err)
	}
	for _, tc := range []struct{ sid, want string }{
		{s1.GetSessionId(), "vxpu-executor-worker"},
		{s2.GetSessionId(), "vxpu-executor-worker-p1"},
		{s3.GetSessionId(), "vxpu-executor-worker-p1"},
	} {
		if sess, ok := srv.workerSessions.Get(tc.sid); !ok || sess.podName != tc.want {
			t.Fatalf("session %q pod = %+v, want %q", tc.sid, sess, tc.want)
		}
	}

	// Verify reference memory never falls back to the 2 GiB CPU container limit
	// on GPU --agent hosts or unknown Kubernetes accelerators.
	cpuPl := PlanPlacement("", 0)
	l4Pl := PlanPlacement("nvidia-l4", 0)
	unknownGPUPl := PlanPlacement("nvidia-mystery-gpu", 0)
	cases := []struct {
		name         string
		placement    Placement
		isLocalAgent bool
		probe        workerProbeResult
		want         int64
	}{
		{"explicit budget wins", cpuPl, true, workerProbeResult{device: "cuda:0", deviceBudgetBytes: budget}, budget},
		{"known accelerator", l4Pl, false, workerProbeResult{device: "cuda:0"}, acceleratorMemoryBytes("nvidia-l4")},
		{"unknown accelerator returns 0", unknownGPUPl, false, workerProbeResult{device: "cuda:0"}, 0},
		{"local agent empty accel returns 0", cpuPl, true, workerProbeResult{device: "cuda:0"}, 0},
		{"k8s cpu pod with gpu device returns 0", cpuPl, false, workerProbeResult{device: "cuda:0"}, 0},
		{"k8s cpu pod falls back to MemoryLimit", cpuPl, false, workerProbeResult{device: "cpu"}, cpuPl.MemoryLimit.Value()},
	}
	for _, tc := range cases {
		if got := workerReferenceMemoryBytes(tc.placement, tc.isLocalAgent, tc.probe); got != tc.want {
			t.Errorf("workerReferenceMemoryBytes(%s) = %d, want %d", tc.name, got, tc.want)
		}
	}
}

func TestWorkerMultiplex_ConcurrentCreatePersistNoDoubleCountAndNoLocks(t *testing.T) {
	ctx := t.Context()

	t.Run("burst packs cleanly without holding locks across RPCs", func(t *testing.T) {
		const totalCalls, perPodCap = 6, 2
		var entered atomic.Int32
		allEntered, releaseCreate := make(chan struct{}), make(chan struct{})
		var once sync.Once

		h := newMultiPodWorkerHarness(t, func(_ string, w *fakeTensorWorker) {
			w.createHook = func(callCtx context.Context) {
				if entered.Add(1) == totalCalls {
					once.Do(func() { close(allEntered) })
				}
				select {
				case <-releaseCreate:
				case <-callCtx.Done():
				}
			}
		})
		srv := NewServer(h.clientset, "test-ns", "test-image", "nvidia-l4")
		srv.agentDialer = h.dialer
		if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: perPodCap}); err != nil {
			t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
		}
		client := startRouterGRPC(t, srv)

		type res struct {
			sid string
			err error
		}
		results := make(chan res, totalCalls)
		for range totalCalls {
			go func() {
				resp, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
				results <- res{resp.GetSessionId(), err}
			}()
		}
		select {
		case <-allEntered:
		case <-time.After(5 * time.Second):
			close(releaseCreate)
			t.Fatalf("timed out waiting for %d concurrent CreateSession RPCs (got %d)", totalCalls, entered.Load())
		}

		// Neither Server.mu nor workerPlacementMu may be held across backend RPCs.
		lockDone := make(chan struct{})
		go func() {
			srv.mu.Lock()
			srv.mu.Unlock()
			srv.workerPlacementMu.Lock()
			srv.workerPlacementMu.Unlock()
			close(lockDone)
		}()
		select {
		case <-lockDone:
		case <-time.After(time.Second):
			close(releaseCreate)
			t.Fatal("Server.mu or workerPlacementMu held across CreateSession RPC")
		}
		close(releaseCreate)

		byPod := make(map[string]int)
		for range totalCalls {
			r := <-results
			if r.err != nil {
				t.Fatalf("concurrent CreateSession: %v", r.err)
			}
			sess, ok := srv.workerSessions.Get(r.sid)
			if !ok {
				t.Fatalf("session %q missing", r.sid)
			}
			byPod[sess.podName]++
		}
		if len(byPod) != 3 {
			t.Fatalf("sessions across %d pods (%v), want 3 pods of 2", len(byPod), byPod)
		}
		for pod, n := range byPod {
			if n != perPodCap {
				t.Errorf("pod %q got %d sessions, want %d", pod, n, perPodCap)
			}
		}
		srv.workerPlacementMu.Lock()
		leaked := len(srv.workerReservations)
		srv.workerPlacementMu.Unlock()
		if leaked != 0 {
			t.Fatalf("workerReservations leaked %d entries", leaked)
		}
	})

	t.Run("no double-count during persistWorkerSession", func(t *testing.T) {
		h := newMultiPodWorkerHarness(t, nil)
		dynClient := newFakeWorkerSessionDynamicClient()
		persistEntered, releasePersist := make(chan struct{}), make(chan struct{})
		var armBlock atomic.Bool
		dynClient.PrependReactor("create", "workersessions", func(k8stesting.Action) (bool, runtime.Object, error) {
			if armBlock.CompareAndSwap(true, false) {
				close(persistEntered)
				<-releasePersist
			}
			return false, nil, nil
		})

		srv := NewServer(h.clientset, "test-ns", "test-image", "nvidia-l4")
		t.Cleanup(func() { _ = srv.Close() })
		srv.agentDialer = h.dialer
		srv.workerSessionReconcileInterval = time.Hour
		srv.UseWorkerSessionClient(dynClient)
		if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 2, MaxPods: 1}); err != nil {
			t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
		}
		client := startRouterGRPC(t, srv)

		// Warm up pod 0 by creating and closing an initial session so its endpoint is cached.
		warm, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
		if err != nil {
			t.Fatalf("warm CreateSession: %v", err)
		}
		if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: warm.GetSessionId()}); err != nil {
			t.Fatalf("warm CloseSession: %v", err)
		}
		armBlock.Store(true)

		err1Ch := make(chan error, 1)
		go func() {
			_, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
			err1Ch <- err
		}()
		select {
		case <-persistEntered:
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for persistWorkerSession")
		}

		// While session 1 is blocked inside persistWorkerSession (already counted in
		// worker active_sessions=1), session 2 must see occupied=1 (not 2) and reach
		// backend CreateSession on the same pod; release the fake dynClient reactor
		// once session 2 reaches the backend worker so both calls complete cleanly.
		var releaseOnce sync.Once
		unblockPersist := func() { releaseOnce.Do(func() { close(releasePersist) }) }
		t.Cleanup(unblockPersist)
		w0 := h.instance("vxpu-executor-worker").worker
		w0.mu.Lock()
		w0.createHook = func(context.Context) { unblockPersist() }
		w0.mu.Unlock()

		s2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
		unblockPersist()
		if err != nil {
			t.Fatalf("CreateSession(2) during persistWorkerSession failed (double-counted?): %v", err)
		}
		if err := <-err1Ch; err != nil {
			t.Fatalf("CreateSession(1): %v", err)
		}
		if sess2, ok := srv.workerSessions.Get(s2.GetSessionId()); !ok || sess2.podName != "vxpu-executor-worker" {
			t.Fatalf("s2 = %+v, want vxpu-executor-worker", sess2)
		}
	})
}

func TestWorkerMultiplex_IdleExpiryAndLiveProbeReclamation(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)
	agentAddr := startAgent(t, &fakeAgent{endpoint: workerAddr})

	now := time.Date(2026, 12, 16, 12, 0, 0, 0, time.UTC)
	srv := NewServer(nil, "", "", "")
	srv.UseLocalAgent(agentAddr)
	srv.workerSessionKeepAlive = time.Minute
	srv.workerSessionNow = func() time.Time { return now }
	if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 1}); err != nil {
		t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
	}
	client := startRouterGRPC(t, srv)

	s1, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if err != nil {
		t.Fatalf("CreateSession(1): %v", err)
	}
	if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"}); status.Code(err) != codes.ResourceExhausted {
		t.Fatalf("CreateSession(at limit) code = %v, want ResourceExhausted", status.Code(err))
	}

	// Simulate the backend Python worker reaping the abandoned session after idle TTL
	// (no CloseSession called and no CRD reconciler in --agent mode).
	worker.mu.Lock()
	delete(worker.sessions, s1.GetSessionId())
	worker.mu.Unlock()
	now = now.Add(2 * time.Minute)

	s2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if err != nil {
		t.Fatalf("CreateSession(after idle expiry): %v", err)
	}
	if _, stillTracked := srv.workerSessions.Get(s1.GetSessionId()); stillTracked {
		t.Errorf("idle-expired session %q was not evicted from workerSessions", s1.GetSessionId())
	}
	if _, ok := srv.workerSessions.Get(s2.GetSessionId()); !ok {
		t.Fatalf("new session %q missing", s2.GetSessionId())
	}
}

func TestWorkerMultiplex_DeviceCompatibilityAndFailFast(t *testing.T) {
	ctx := t.Context()

	for _, tc := range []struct {
		raw      string
		wantFam  string
		wantCode codes.Code
	}{
		{"", "", codes.OK},
		{"cpu", "cpu", codes.OK},
		{"cpu:0", "cpu", codes.OK},
		{"cuda", "cuda", codes.OK},
		{"cuda:1", "cuda", codes.OK},
		{"xla:1", "xla", codes.OK},
		{"tpu:1", "xla", codes.OK},
		{"mps", "mps", codes.OK},
		{"mps:0", "mps", codes.OK},
		{"bogus", "", codes.InvalidArgument},
		{"cuda:-1", "", codes.InvalidArgument},
		{"cuda:foo", "", codes.InvalidArgument},
	} {
		fam, err := parseRequestedDevice(tc.raw)
		if status.Code(err) != tc.wantCode || fam != tc.wantFam {
			t.Errorf("parseRequestedDevice(%q) = (%q, %v), want (%q, %v)", tc.raw, fam, status.Code(err), tc.wantFam, tc.wantCode)
		}
	}

	// CUDA router: valid indexed devices (cuda:1, cpu:0) pack onto pod 0;
	// invalid or incompatible devices fail fast without spawning any extra pods.
	h := newMultiPodWorkerHarness(t, nil)
	srv := NewServer(h.clientset, "test-ns", "test-image", "nvidia-l4")
	srv.agentDialer = h.dialer
	if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 4}); err != nil {
		t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
	}
	client := startRouterGRPC(t, srv)

	for _, dev := range []string{"cuda:1", "cpu:0"} {
		s, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: dev})
		if err != nil {
			t.Fatalf("CreateSession(%q): %v", dev, err)
		}
		if sess, ok := srv.workerSessions.Get(s.GetSessionId()); !ok || sess.podName != "vxpu-executor-worker" {
			t.Fatalf("CreateSession(%q) pod = %+v, want vxpu-executor-worker", dev, sess)
		}
	}
	for _, tc := range []struct {
		dev  string
		want codes.Code
	}{
		{"bogus", codes.InvalidArgument},
		{"mps", codes.FailedPrecondition},
		{"mps:0", codes.FailedPrecondition},
		{"tpu", codes.FailedPrecondition},
		{"xla:0", codes.FailedPrecondition},
	} {
		if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: tc.dev}); status.Code(err) != tc.want {
			t.Errorf("CreateSession(%q) code = %v, want %v", tc.dev, status.Code(err), tc.want)
		}
	}
	pods, err := h.clientset.CoreV1().Pods("test-ns").List(ctx, metav1.ListOptions{})
	if err != nil || len(pods.Items) != 1 {
		t.Fatalf("pods after invalid/mismatched device requests = %d (err=%v), want 1 (no unbounded scale-out)", len(pods.Items), err)
	}

	// MPS router with probed "mps:0" worker accepts mps, mps:0, and cpu, and fails fast on cuda/tpu.
	hMPS := newMultiPodWorkerHarness(t, func(_ string, w *fakeTensorWorker) {
		w.statusResp = &pb.GetWorkerStatusResponse{Device: "mps:0"}
	})
	srvMPS := NewServer(hMPS.clientset, "test-ns", "test-image", "mac-m4-pro")
	srvMPS.agentDialer = hMPS.dialer
	if err := srvMPS.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 4}); err != nil {
		t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
	}
	mpsClient := startRouterGRPC(t, srvMPS)
	for _, dev := range []string{"mps", "mps:0", "cpu"} {
		if _, err := mpsClient.CreateSession(ctx, &pb.CreateSessionRequest{Device: dev}); err != nil {
			t.Fatalf("MPS CreateSession(%q): %v", dev, err)
		}
	}
	for _, dev := range []string{"cuda", "tpu"} {
		if _, err := mpsClient.CreateSession(ctx, &pb.CreateSessionRequest{Device: dev}); status.Code(err) != codes.FailedPrecondition {
			t.Errorf("MPS CreateSession(%q) code = %v, want FailedPrecondition", dev, status.Code(err))
		}
	}

	// CPU Kubernetes router with probed "cpu" worker: requesting "cuda" fails fast instead of scaling out.
	hCPU := newMultiPodWorkerHarness(t, func(_ string, w *fakeTensorWorker) {
		w.statusResp = &pb.GetWorkerStatusResponse{Device: "cpu"}
	})
	srvCPU := NewServer(hCPU.clientset, "test-ns", "test-image", "")
	srvCPU.agentDialer = hCPU.dialer
	if err := srvCPU.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 4}); err != nil {
		t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
	}
	cpuClient := startRouterGRPC(t, srvCPU)
	if _, err := cpuClient.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cpu"}); err != nil {
		t.Fatalf("CPU CreateSession: %v", err)
	}
	if _, err := cpuClient.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"}); status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("CreateSession(cuda on cpu pod) code = %v, want FailedPrecondition", status.Code(err))
	}
	if cpuPods, err := hCPU.clientset.CoreV1().Pods("test-ns").List(ctx, metav1.ListOptions{}); err != nil || len(cpuPods.Items) != 1 {
		t.Fatalf("CPU pods = %d (err=%v), want 1", len(cpuPods.Items), err)
	}
}

func TestWorkerMultiplex_CrashedWorkerRecoveryAndSlowProbeSpill(t *testing.T) {
	ctx := t.Context()

	t.Run("crashed subprocess recovers slot on k8s pod", func(t *testing.T) {
		h := newMultiPodWorkerHarness(t, nil)
		srv := NewServer(h.clientset, "test-ns", "test-image", "nvidia-l4")
		srv.agentDialer = h.dialer
		srv.workerStatusTimeout = 200 * time.Millisecond
		if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 1, MaxPods: 1}); err != nil {
			t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
		}
		client := startRouterGRPC(t, srv)

		if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"}); err != nil {
			t.Fatalf("CreateSession(1): %v", err)
		}

		// Simulate the worker subprocess crashing while vxpu-agent remains up and can respawn it.
		inst := h.instance("vxpu-executor-worker")
		deadLis, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		deadAddr := deadLis.Addr().String()
		_ = deadLis.Close()
		srv.recordWorkerEndpoint(ctx, inst.podIP, deadAddr, "vxpu-executor-worker")

		respawned := newFakeTensorWorker()
		respawned.sessionPrefix = "respawned"
		respawnedAddr := startFakeWorkerServer(t, respawned)
		inst.agent.setEndpoint(respawnedAddr)
		inst.agent.setStatus(&pb.ProcessStatus{Id: "executor", Process: "executor", State: "exited", ExitCode: 137})

		s2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
		if err != nil {
			t.Fatalf("CreateSession(after worker crash): %v", err)
		}
		if sess2, ok := srv.workerSessions.Get(s2.GetSessionId()); !ok || sess2.endpoint != respawnedAddr || sess2.podName != "vxpu-executor-worker" {
			t.Fatalf("recovered session = %+v, want endpoint=%q pod=vxpu-executor-worker", sess2, respawnedAddr)
		}
	})

	t.Run("crashed subprocess recovers in local --agent mode", func(t *testing.T) {
		deadWorker := newFakeTensorWorker()
		deadAddr, stopDead := startStoppableTestGRPC(t, func(s *grpc.Server) {
			pb.RegisterTensorWorkerServer(s, deadWorker)
		})

		ag := &fakeAgent{endpoint: deadAddr}
		agentAddr := startAgent(t, ag)
		srv := NewServer(nil, "", "", "")
		srv.UseLocalAgent(agentAddr)
		srv.workerStatusTimeout = 200 * time.Millisecond
		if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 1}); err != nil {
			t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
		}
		client := startRouterGRPC(t, srv)

		if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"}); err != nil {
			t.Fatalf("CreateSession(1): %v", err)
		}
		stopDead()
		respawned := newFakeTensorWorker()
		respawnedAddr := startFakeWorkerServer(t, respawned)
		ag.setEndpoint(respawnedAddr)
		ag.setStatus(&pb.ProcessStatus{Id: "executor", Process: "executor", State: "exited", ExitCode: 1})

		s2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
		if err != nil {
			t.Fatalf("CreateSession(after local worker crash): %v", err)
		}
		if sess2, ok := srv.workerSessions.Get(s2.GetSessionId()); !ok || sess2.endpoint != respawnedAddr {
			t.Fatalf("recovered local session = %+v, want endpoint=%q", sess2, respawnedAddr)
		}
	})

	t.Run("hung running worker times out bounded and spills", func(t *testing.T) {
		blockProbe := make(chan struct{})
		t.Cleanup(func() { close(blockProbe) })

		h := newMultiPodWorkerHarness(t, nil)
		srv := NewServer(h.clientset, "test-ns", "test-image", "nvidia-l4")
		srv.agentDialer = h.dialer
		srv.workerStatusTimeout = 100 * time.Millisecond
		if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 2}); err != nil {
			t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
		}
		client := startRouterGRPC(t, srv)

		if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"}); err != nil {
			t.Fatalf("CreateSession(1): %v", err)
		}
		w0 := h.instance("vxpu-executor-worker").worker
		w0.mu.Lock()
		w0.statusBlock = blockProbe
		w0.mu.Unlock()

		start := time.Now()
		s2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
		if err != nil {
			t.Fatalf("CreateSession(2): %v", err)
		}
		if elapsed := time.Since(start); elapsed > 2*time.Second {
			t.Fatalf("CreateSession took %v, expected bounded probe timeout near 100ms", elapsed)
		}
		if sess2, ok := srv.workerSessions.Get(s2.GetSessionId()); !ok || sess2.podName != "vxpu-executor-worker-p1" {
			t.Fatalf("session 2 = %+v, want vxpu-executor-worker-p1", sess2)
		}
	})
}

func TestWorkerMultiplex_MultiHostTPUSlice(t *testing.T) {
	ctx := t.Context()
	h := newMultiPodWorkerHarness(t, func(_ string, w *fakeTensorWorker) {
		w.statusResp = &pb.GetWorkerStatusResponse{Device: "xla:0"}
	})
	dynClient := newFakeWorkerSessionDynamicClient()

	srv := NewServer(h.clientset, "test-ns", "test-image", "tpu-v6e-slice:4x4")
	t.Cleanup(func() { _ = srv.Close() })
	srv.agentDialer = h.dialer
	srv.workerSessionReconcileInterval = time.Hour
	srv.UseWorkerSessionClient(dynClient)
	if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 1, MaxPods: 2}); err != nil {
		t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
	}
	client := startRouterGRPC(t, srv)

	s1, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "tpu:0"})
	if err != nil {
		t.Fatalf("CreateSession(slice 0): %v", err)
	}
	// Mark slice 0's live session count on its worker status so pool 0 is observed full.
	h.instance("vxpu-executor-worker-0").worker.mu.Lock()
	h.instance("vxpu-executor-worker-0").worker.statusResp = &pb.GetWorkerStatusResponse{Device: "xla:0", ActiveSessions: 1}
	h.instance("vxpu-executor-worker-0").worker.mu.Unlock()

	s2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "tpu:1"})
	if err != nil {
		t.Fatalf("CreateSession(slice 1): %v", err)
	}
	h.instance("vxpu-executor-worker-p1-0").worker.mu.Lock()
	h.instance("vxpu-executor-worker-p1-0").worker.statusResp = &pb.GetWorkerStatusResponse{Device: "xla:0", ActiveSessions: 1}
	h.instance("vxpu-executor-worker-p1-0").worker.mu.Unlock()

	if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "tpu"}); status.Code(err) != codes.ResourceExhausted {
		t.Fatalf("CreateSession(slice 2 over MaxPods=2) code = %v, want ResourceExhausted", status.Code(err))
	}

	sess1, _ := srv.workerSessions.Get(s1.GetSessionId())
	sess2, _ := srv.workerSessions.Get(s2.GetSessionId())
	if sess1.podName != "vxpu-executor-worker-0" || sess2.podName != "vxpu-executor-worker-p1-0" {
		t.Fatalf("slice session pods = (%q, %q), want (vxpu-executor-worker-0, vxpu-executor-worker-p1-0)", sess1.podName, sess2.podName)
	}

	// Reconciling keeps both healthy 4-pod slices alive, then prunes slice 1 when a peer fails.
	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions(healthy): %v", err)
	}
	if _, ok := srv.workerSessions.Get(s2.GetSessionId()); !ok {
		t.Fatalf("healthy slice 1 session %q was pruned by reconcileWorkerSessions", s2.GetSessionId())
	}
	peer, err := h.clientset.CoreV1().Pods("test-ns").Get(ctx, "vxpu-executor-worker-p1-2", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get peer pod vxpu-executor-worker-p1-2: %v", err)
	}
	peer.Status.Phase = corev1.PodFailed
	if _, err := h.clientset.CoreV1().Pods("test-ns").UpdateStatus(ctx, peer, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("fail peer pod: %v", err)
	}
	if err := srv.reconcileWorkerSessions(ctx); err != nil {
		t.Fatalf("reconcileWorkerSessions(peer failed): %v", err)
	}
	if _, ok := srv.workerSessions.Get(s2.GetSessionId()); ok {
		t.Fatalf("slice 1 session %q should have been pruned after peer pod failed", s2.GetSessionId())
	}
	if _, ok := srv.workerSessions.Get(s1.GetSessionId()); !ok {
		t.Fatalf("healthy slice 0 session %q should remain active", s1.GetSessionId())
	}
}
