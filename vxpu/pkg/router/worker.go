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
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

const (
	// workerPodID is the pod name suffix used when placing a TensorWorker pod in Kubernetes.
	workerPodID = "worker"

	// workerMaxMsgSize matches vxpu.server.MAX_MESSAGE_BYTES (1 GiB)
	// so large tensor transfers pass through without extra framing.
	workerMaxMsgSize = 1024 * 1024 * 1024

	// defaultWorkerCreateTimeout bounds CreateSession calls that carry no
	// deadline while waiting for a freshly started worker process to open its port.
	defaultWorkerCreateTimeout = 30 * time.Second

	// workerDiagnosticTimeout bounds the single GetProcess lookup made when
	// CreateSession fails on the worker RPC.
	workerDiagnosticTimeout = 5 * time.Second

	// defaultWorkerStatusTimeout bounds each live GetWorkerStatus RPC made while
	// assembling RouterStatus so slow or unreachable workers degrade gracefully.
	defaultWorkerStatusTimeout = 2 * time.Second
)

// workerSession records the backend worker target and metadata for an active TensorWorker session.
type workerSession struct {
	// endpoint is the host:port of the backend TensorWorker gRPC server.
	endpoint string

	// agentHost is the agent host or host:port supervising the worker process.
	agentHost string

	// podName is the Kubernetes Pod hosting the worker agent, or empty in local-agent mode.
	podName string

	// device is the resolved PyTorch device assigned to the session.
	device string

	// keepAlive is the idle expiry duration for this session.
	keepAlive time.Duration

	// createdAt is the timestamp when the router recorded the session.
	createdAt time.Time

	// cachedGen is the monotonic generation assigned when this entry was inserted
	// into workerSessions after durable persistence completed.
	cachedGen uint64

	// acceptedGen is the monotonic generation assigned when the backend worker
	// accepted CreateSession, used to avoid double-counting or stale overrides.
	acceptedGen uint64

	// lastUsedUnixNano stores the Unix nanoseconds of the last observed RPC activity.
	lastUsedUnixNano atomic.Int64
}

func newWorkerSession(endpoint, agentHost, podName, device string, keepAlive time.Duration, createdAt, lastUsedAt time.Time) *workerSession {
	sess := &workerSession{
		endpoint:  endpoint,
		agentHost: agentHost,
		podName:   podName,
		device:    device,
		keepAlive: keepAlive,
		createdAt: createdAt,
	}
	sess.lastUsedUnixNano.Store(lastUsedAt.UnixNano())
	return sess
}

func (w *workerSession) touch(now time.Time) {
	w.lastUsedUnixNano.Store(now.UnixNano())
}

func (w *workerSession) lastUsed() time.Time {
	return time.Unix(0, w.lastUsedUnixNano.Load())
}

func (s *Server) createWorkerTimeout() time.Duration {
	if s.workerCreateTimeout > 0 {
		return s.workerCreateTimeout
	}
	return defaultWorkerCreateTimeout
}

func (s *Server) workerStatusRPCTimeout() time.Duration {
	if s.workerStatusTimeout > 0 {
		return s.workerStatusTimeout
	}
	return defaultWorkerStatusTimeout
}

// workerEndpoint tracks the active TensorWorker gRPC endpoint and optional
// Kubernetes Pod name for one vxpu-agent host.
type workerEndpoint struct {
	// endpoint is the gRPC address of the TensorWorker process.
	endpoint string
	// podName is the Kubernetes Pod hosting the worker, or empty in local-agent mode or when unknown.
	podName string
}

type workerTarget struct {
	// podName is the Kubernetes Pod hosting the worker, or empty in local-agent mode.
	podName string
	// agentHost is the vxpu-agent address supervising the worker process.
	agentHost string
	// endpoint is the gRPC address of the TensorWorker process.
	endpoint string
	// routerSessions is the number of live sessions the router currently tracks for endpoint.
	routerSessions int32
}

func (s *Server) snapshotWorkerTargets() []workerTarget {
	s.mu.RLock()
	endpoints := maps.Clone(s.workerEndpoints)
	s.mu.RUnlock()

	sessions := s.workerSessions.Snapshot()
	byEndpoint := make(map[string]*workerTarget, len(endpoints))
	getOrAdd := func(endpoint, agentHost string) *workerTarget {
		t, ok := byEndpoint[endpoint]
		if !ok {
			t = &workerTarget{agentHost: agentHost, endpoint: endpoint}
			byEndpoint[endpoint] = t
			return t
		}
		if t.agentHost == "" || (agentHost != "" && agentHost < t.agentHost) {
			t.agentHost = agentHost
		}
		return t
	}
	for agentHost, entry := range endpoints {
		if entry.endpoint != "" {
			t := getOrAdd(entry.endpoint, agentHost)
			if t.podName == "" && entry.podName != "" {
				t.podName = entry.podName
			}
		}
	}
	for _, sess := range sessions {
		if sess == nil || sess.endpoint == "" {
			continue
		}
		t := getOrAdd(sess.endpoint, sess.agentHost)
		t.routerSessions++
		if t.podName == "" && sess.podName != "" {
			t.podName = sess.podName
		}
	}
	if len(byEndpoint) == 0 {
		return nil
	}

	singlePodFallback := len(byEndpoint) == 1 && !s.hasLocalAgent() && s.clientset != nil
	targets := make([]workerTarget, 0, len(byEndpoint))
	for _, t := range byEndpoint {
		if t.podName == "" && singlePodFallback {
			t.podName = "vxpu-executor-" + workerPodID
		}
		targets = append(targets, *t)
	}
	slices.SortFunc(targets, func(a, b workerTarget) int {
		return cmp.Or(
			cmp.Compare(a.podName, b.podName),
			cmp.Compare(a.endpoint, b.endpoint),
			cmp.Compare(a.agentHost, b.agentHost),
		)
	})
	return targets
}

func formatWorkerStatusError(err error) string {
	if st, ok := status.FromError(err); ok {
		return fmt.Sprintf("%s: %s", st.Code(), st.Message())
	}
	return err.Error()
}

// queryWorkerStatuses queries GetWorkerStatus concurrently across every active
// TensorWorker endpoint known to the router with a bounded per-worker timeout.
// It never holds Server.mu across RPCs and records per-worker failures in
// WorkerPodInfo.LastError instead of failing the caller.
func (s *Server) queryWorkerStatuses(ctx context.Context) []*pb.WorkerPodInfo {
	targets := s.snapshotWorkerTargets()
	if len(targets) == 0 {
		return nil
	}

	timeout := s.workerStatusRPCTimeout()
	results := make([]*pb.WorkerPodInfo, len(targets))
	var wg sync.WaitGroup
	for i, target := range targets {
		wg.Add(1)
		go func(idx int, tgt workerTarget) {
			defer wg.Done()
			info := &pb.WorkerPodInfo{
				PodName:        tgt.podName,
				AgentHost:      tgt.agentHost,
				Endpoint:       tgt.endpoint,
				ActiveSessions: tgt.routerSessions,
			}
			conn, err := s.workerConn(tgt.endpoint)
			if err != nil {
				info.LastError = formatWorkerStatusError(err)
				results[idx] = info
				return
			}
			callCtx, cancel := context.WithTimeout(ctx, timeout)
			defer cancel()
			resp, err := pb.NewTensorWorkerClient(conn).GetWorkerStatus(callCtx, &pb.GetWorkerStatusRequest{})
			if err != nil {
				info.LastError = formatWorkerStatusError(err)
				results[idx] = info
				return
			}
			info.Device = resp.GetDevice()
			info.ActiveSessions = resp.GetActiveSessions()
			info.SharedDeviceWeights = resp.GetSharedDeviceWeights()
			info.Tiers = resp.GetTiers()
			results[idx] = info
		}(i, target)
	}
	wg.Wait()
	return results
}

// workerConn returns a pooled gRPC connection to the unified runtime server
// serving TensorWorker at endpoint.
func (s *Server) workerConn(endpoint string) (*grpc.ClientConn, error) {
	if endpoint == "" {
		return nil, status.Error(codes.InvalidArgument, "worker endpoint cannot be empty")
	}
	conn, err := s.executorConn(endpoint)
	if err != nil {
		return nil, status.Errorf(codes.Internal, "connecting to worker at %s: %v", endpoint, err)
	}
	return conn, nil
}

func withDefaultTimeout(ctx context.Context, timeout time.Duration) (context.Context, context.CancelFunc) {
	if _, hasDeadline := ctx.Deadline(); hasDeadline {
		return ctx, func() {}
	}
	return context.WithTimeout(ctx, timeout)
}

// pruneWorkerSessionsForEndpoint removes all worker sessions bound to endpoint
// (and matching agentHost when non-empty) and deletes their WorkerSession CRs.
// Callers must not hold s.mu.
func (s *Server) pruneWorkerSessionsForEndpoint(ctx context.Context, agentHost, endpoint string) {
	if endpoint == "" {
		return
	}
	var dropped []string
	s.workerSessions.DeleteFunc(func(sid string, sess *workerSession) bool {
		if sess.endpoint != endpoint {
			return false
		}
		if agentHost != "" && sess.agentHost != agentHost {
			return false
		}
		dropped = append(dropped, sid)
		return true
	})
	for _, sid := range dropped {
		s.deleteWorkerSessionCR(ctx, sid)
	}
}

// syncWorkerEndpointIfTracked updates an existing workerEndpoints entry when
// startRuntime observes a new port on an agent host already tracked for
// TensorWorker sessions. Hosts not tracked in workerEndpoints (such as
// dedicated model-serving pods) are left untouched so worker-pod pruning does
// not interfere with serving connections.
func (s *Server) syncWorkerEndpointIfTracked(ctx context.Context, agentHost, endpoint string) {
	s.mu.RLock()
	prevEntry, ok := s.workerEndpoints[agentHost]
	s.mu.RUnlock()
	if !ok || prevEntry.endpoint == endpoint {
		return
	}
	s.recordWorkerEndpoint(ctx, agentHost, endpoint, prevEntry.podName)
}

// recordWorkerEndpoint updates the active worker endpoint and optional pod name
// for agentHost. When the worker restarts on a new port, it closes and removes
// the previous endpoint's pooled connection and drops stale sessions bound to it.
func (s *Server) recordWorkerEndpoint(ctx context.Context, agentHost, endpoint, podName string) {
	s.mu.Lock()
	if s.workerEndpoints == nil {
		s.workerEndpoints = make(map[string]workerEndpoint)
	}
	prevEntry := s.workerEndpoints[agentHost]
	prev := prevEntry.endpoint
	if podName == "" {
		podName = prevEntry.podName
	}
	if prev == endpoint {
		if prevEntry.podName != podName {
			s.workerEndpoints[agentHost] = workerEndpoint{endpoint: endpoint, podName: podName}
		}
		s.mu.Unlock()
		return
	}
	s.workerEndpoints[agentHost] = workerEndpoint{endpoint: endpoint, podName: podName}
	var staleConn *grpc.ClientConn
	if prev != "" {
		staleConn = s.conns[prev]
		delete(s.conns, prev)
	}
	s.mu.Unlock()

	if prev == "" {
		return
	}
	if staleConn != nil {
		if err := staleConn.Close(); err != nil {
			klog.FromContext(ctx).Error(err, "closing stale worker connection", "endpoint", prev, "agent", agentHost)
		}
	}
	s.pruneWorkerSessionsForEndpoint(ctx, agentHost, prev)
}

// dropWorkerEndpointForHost removes any tracked worker endpoint for agentHost
// and closes its pooled gRPC connection unless a serving executor still owns it.
func (s *Server) dropWorkerEndpointForHost(ctx context.Context, agentHost string) {
	if agentHost == "" {
		return
	}
	s.mu.Lock()
	endpoint := s.workerEndpoints[agentHost].endpoint
	delete(s.workerEndpoints, agentHost)
	var staleConn *grpc.ClientConn
	if endpoint != "" {
		if _, serving := s.executors[endpoint]; !serving {
			staleConn = s.conns[endpoint]
			delete(s.conns, endpoint)
		}
	}
	s.mu.Unlock()

	if staleConn != nil {
		if err := staleConn.Close(); err != nil {
			klog.FromContext(ctx).Error(err, "closing dead worker connection", "endpoint", endpoint, "agent", agentHost)
		}
	}
}

// dropWorkerEndpoint closes and removes a dead worker endpoint's pooled
// connection and drops any sessions bound to it.
func (s *Server) dropWorkerEndpoint(ctx context.Context, agentHost, endpoint string) {
	s.mu.Lock()
	if s.workerEndpoints[agentHost].endpoint == endpoint {
		delete(s.workerEndpoints, agentHost)
	}
	staleConn := s.conns[endpoint]
	delete(s.conns, endpoint)
	s.mu.Unlock()

	if staleConn != nil {
		if err := staleConn.Close(); err != nil {
			klog.FromContext(ctx).Error(err, "closing dead worker connection", "endpoint", endpoint, "agent", agentHost)
		}
	}
	s.pruneWorkerSessionsForEndpoint(ctx, agentHost, endpoint)
}

// startWorker asks the agent at host to start the unified executor process
// that serves TensorWorker and returns its published endpoint.
func (s *Server) startWorker(ctx context.Context, host string) (string, error) {
	var (
		endpoint string
		err      error
	)
	if s.hasLocalAgent() {
		endpoint, err = s.startAgentProcess(ctx, host, executorProcessName)
	} else {
		callCtx, cancel := withDefaultTimeout(ctx, s.createWorkerTimeout())
		defer cancel()
		endpoint, err = s.startAgentProcess(callCtx, host, executorProcessName, grpc.WaitForReady(true))
	}
	if err != nil {
		return "", err
	}
	s.recordWorkerEndpoint(ctx, host, endpoint, "")
	return endpoint, nil
}

// diagnoseWorkerCreateError queries the agent's process table once after a
// failed CreateSession RPC to surface crash exit status and output when the
// runtime process is no longer running.
func (s *Server) diagnoseWorkerCreateError(ctx context.Context, agentHost, endpoint string, origErr error) error {
	if ctx.Err() != nil {
		return origErr
	}
	conn, err := s.agentConn(agentHost)
	if err != nil {
		return origErr
	}
	diagCtx, cancel := context.WithTimeout(ctx, workerDiagnosticTimeout)
	defer cancel()
	resp, err := pb.NewAgentClient(conn).GetProcess(diagCtx, &pb.GetProcessRequest{Id: executorProcessName})
	if err != nil {
		return origErr
	}
	st := resp.GetStatus()
	if st == nil || st.GetState() == "" || st.GetState() == "running" {
		return origErr
	}
	s.dropWorkerEndpoint(ctx, agentHost, endpoint)
	return status.Errorf(codes.Unavailable, "worker %s", formatWorkerExit(st))
}

func formatWorkerExit(st *pb.ProcessStatus) string {
	if out := strings.TrimSpace(st.GetOutput()); out != "" {
		return fmt.Sprintf("%s: %s", st.GetState(), out)
	}
	return st.GetState()
}

// workerClientForSession resolves the pooled TensorWorkerClient for sessionID.
func (s *Server) workerClientForSession(ctx context.Context, sessionID string) (pb.TensorWorkerClient, *workerSession, error) {
	if sessionID == "" {
		return nil, nil, status.Error(codes.InvalidArgument, "session_id is required")
	}
	sess, ok := s.workerSessions.Get(sessionID)
	if !ok {
		sess, ok = s.lookupWorkerSessionFromStore(ctx, sessionID)
		if !ok {
			return nil, nil, status.Errorf(codes.NotFound, "session %q not found", sessionID)
		}
	}
	conn, err := s.workerConn(sess.endpoint)
	if err != nil {
		return nil, nil, err
	}
	return pb.NewTensorWorkerClient(conn), sess, nil
}

func (s *Server) ensureWorkerSlice(ctx context.Context, agentHosts []string) ([]string, error) {
	if len(agentHosts) == 1 {
		ep, err := s.startWorker(ctx, agentHosts[0])
		if err != nil {
			return nil, err
		}
		return []string{ep}, nil
	}
	inspectCtx := ctx
	var callOpts []grpc.CallOption
	if !s.hasLocalAgent() {
		var cancel context.CancelFunc
		inspectCtx, cancel = withDefaultTimeout(ctx, s.createWorkerTimeout())
		defer cancel()
		callOpts = append(callOpts, grpc.WaitForReady(true))
	}
	st, err := s.inspectSliceProcess(inspectCtx, agentHosts, executorProcessName, callOpts...)
	if err != nil {
		return nil, err
	}
	if st.allRunning {
		for i, host := range agentHosts {
			s.recordWorkerEndpoint(ctx, host, st.endpoints[i], "")
		}
		return st.endpoints, nil
	}
	if st.anyRunning || st.exited != nil {
		for i, host := range agentHosts {
			if st.endpoints[i] != "" {
				s.dropWorkerEndpoint(ctx, host, st.endpoints[i])
			}
		}
		if stopErrs := s.stopSliceProcess(inspectCtx, agentHosts, executorProcessName); len(stopErrs) > 0 {
			return nil, errors.Join(stopErrs...)
		}
	}
	return s.startProcessSlice(ctx, agentHosts, executorProcessName, s.startWorker, s.dropWorkerEndpoint)
}

// CreateSession places a TensorWorker session on a compatible worker pool (or
// local agent) with available session and memory headroom, starts the worker
// process or multi-host TPU slice if needed, opens a session on the worker,
// and records the session-to-worker mapping.
func (s *Server) CreateSession(ctx context.Context, req *pb.CreateSessionRequest) (*pb.CreateSessionResponse, error) {
	log := klog.FromContext(ctx)
	placement := PlanPlacement(s.accelerator, 0)
	chosen, err := s.reserveWorkerPlacement(ctx, placement, req.GetDevice())
	if err != nil {
		return nil, err
	}
	stage := workerResPreCreate
	var acceptGen uint64
	defer func() { s.releaseWorkerReservation(chosen.reserveKey, stage, acceptGen) }()

	agentHosts := chosen.agentHosts
	if len(agentHosts) == 0 {
		agentHosts, err = s.getOrStartPods(ctx, chosen.modelID, &placement)
		if err != nil {
			if ctx.Err() != nil {
				return nil, status.FromContextError(ctx.Err()).Err()
			}
			return nil, status.Errorf(codes.Internal, "placing worker: %v", err)
		}
	}
	if len(agentHosts) == 0 || agentHosts[0] == "" {
		return nil, status.Error(codes.Unavailable, "worker pod has no IP assigned yet")
	}

	endpoints, err := s.ensureWorkerSlice(ctx, agentHosts)
	if err != nil {
		return nil, err
	}
	var podName string
	if !s.hasLocalAgent() && s.clientset != nil {
		podName = chosen.podName
		for i, host := range agentHosts {
			name := podName
			if len(agentHosts) > 1 && chosen.modelID != "" {
				name = executorWorkerPodName(chosen.modelID, i)
			}
			s.recordWorkerEndpoint(ctx, host, endpoints[i], name)
		}
	}
	agentHost, endpoint := agentHosts[0], endpoints[0]

	conn, err := s.workerConn(endpoint)
	if err != nil {
		return nil, err
	}

	callCtx, cancel := withDefaultTimeout(ctx, s.createWorkerTimeout())
	defer cancel()
	workerClient := pb.NewTensorWorkerClient(conn)
	resp, err := workerClient.CreateSession(callCtx, req, grpc.WaitForReady(true))
	if err != nil {
		return nil, s.diagnoseWorkerCreateError(ctx, agentHost, endpoint, err)
	}
	sessionID := resp.GetSessionId()
	if sessionID == "" {
		return nil, status.Error(codes.Internal, "worker returned empty session_id")
	}

	// Transition the reservation once the backend worker accepts the session so
	// concurrent probes during persistWorkerSession do not double-count it.
	acceptGen = s.markWorkerReservationPendingPersist(chosen.reserveKey)
	stage = workerResPendingPersist

	now := s.workerSessionNowTime()
	sess := newWorkerSession(endpoint, agentHost, podName, resp.GetDevice(), s.effectiveWorkerSessionKeepAlive(), now, now)
	if err := s.persistWorkerSession(ctx, sessionID, sess); err != nil {
		// Best-effort close on the backend worker so failed persistence does not leak a session.
		if ctx.Err() == nil {
			closeCtx, closeCancel := context.WithTimeout(ctx, workerDiagnosticTimeout)
			if _, closeErr := workerClient.CloseSession(closeCtx, &pb.CloseSessionRequest{SessionId: sessionID}); closeErr != nil {
				log.Error(closeErr, "closing orphaned worker session after persistence failure", "session_id", sessionID)
			}
			closeCancel()
		}
		return nil, status.Errorf(codes.Internal, "persisting worker session: %v", err)
	}

	s.commitWorkerSession(chosen.reserveKey, acceptGen, sessionID, sess)
	stage = workerResCommitted
	log.Info("Created TensorWorker session", "session_id", sessionID, "device", resp.GetDevice(), "endpoint", endpoint, "agent", agentHost, "pod", podName)
	return resp, nil
}

// CloseSession forwards session closure to the backend worker and releases the
// router's session tracking. Closing an unknown session succeeds with zero
// freed tensors.
func (s *Server) CloseSession(ctx context.Context, req *pb.CloseSessionRequest) (*pb.CloseSessionResponse, error) {
	sessionID := req.GetSessionId()
	if sessionID == "" {
		return nil, status.Error(codes.InvalidArgument, "session_id is required")
	}
	sess, ok := s.workerSessions.Get(sessionID)
	if !ok {
		sess, ok = s.lookupWorkerSessionFromStore(ctx, sessionID)
		if !ok {
			return &pb.CloseSessionResponse{FreedTensors: 0}, nil
		}
	}
	conn, err := s.workerConn(sess.endpoint)
	if err != nil {
		return nil, err
	}
	resp, err := pb.NewTensorWorkerClient(conn).CloseSession(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.deleteWorkerSession(ctx, sessionID)
		}
		return nil, err
	}
	s.deleteWorkerSession(ctx, sessionID)
	klog.FromContext(ctx).Info("Closed TensorWorker session", "session_id", sessionID, "endpoint", sess.endpoint, "freed_tensors", resp.GetFreedTensors(), "freed_functions", resp.GetFreedFunctions())
	return resp, nil
}

// PutTensor forwards a tensor upload directly to the session's backend worker.
func (s *Server) PutTensor(ctx context.Context, req *pb.PutTensorRequest) (*pb.PutTensorResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.PutTensor(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.deleteWorkerSession(ctx, req.GetSessionId())
		}
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	return resp, nil
}

// GetTensor forwards a tensor download directly to the session's backend worker.
func (s *Server) GetTensor(ctx context.Context, req *pb.GetTensorRequest) (*pb.GetTensorResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.GetTensor(ctx, req)
	if err != nil {
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	return resp, nil
}

// RunOp forwards an operator invocation directly to the session's backend worker.
func (s *Server) RunOp(ctx context.Context, req *pb.RunOpRequest) (*pb.RunOpResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.RunOp(ctx, req)
	if err != nil {
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	return resp, nil
}

// FreeTensors forwards tensor handle release directly to the session's backend worker.
func (s *Server) FreeTensors(ctx context.Context, req *pb.FreeTensorsRequest) (*pb.FreeTensorsResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.FreeTensors(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.deleteWorkerSession(ctx, req.GetSessionId())
		}
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	return resp, nil
}

// Sync forwards a device synchronization barrier directly to the session's
// backend worker.
func (s *Server) Sync(ctx context.Context, req *pb.SyncRequest) (*pb.SyncResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.Sync(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.deleteWorkerSession(ctx, req.GetSessionId())
		}
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	return resp, nil
}

// DefineFunction forwards a straight-line op-graph function definition directly
// to the session's backend worker.
func (s *Server) DefineFunction(ctx context.Context, req *pb.DefineFunctionRequest) (*pb.DefineFunctionResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.DefineFunction(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.deleteWorkerSession(ctx, req.GetSessionId())
		}
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	return resp, nil
}

// workerPackageKeyPattern validates compiled package keys before staging or
// forwarding to TensorWorker, matching vxpu-agent's StagePackages validation.
var workerPackageKeyPattern = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$`)

// LoadCompiledFunction stages a compiled .pt2 graph package on the session's
// worker host via vxpu-agent StagePackages and loads it into the TensorWorker
// session as a callable function handle.
func (s *Server) LoadCompiledFunction(ctx context.Context, req *pb.LoadCompiledFunctionRequest) (*pb.LoadCompiledFunctionResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	key := strings.TrimSpace(req.GetPackageKey())
	if !workerPackageKeyPattern.MatchString(key) {
		return nil, status.Errorf(codes.InvalidArgument, "invalid package_key %q", req.GetPackageKey())
	}
	model := strings.TrimSpace(req.GetModel())

	agentConn, err := s.agentConn(sess.agentHost)
	if err != nil {
		return nil, err
	}
	if _, err := pb.NewAgentClient(agentConn).StagePackages(ctx, &pb.StagePackagesRequest{
		Model: model,
		Keys:  []string{key},
	}); err != nil {
		return nil, status.Errorf(status.Code(err), "staging package %q: %s", key, status.Convert(err).Message())
	}

	fwd := &pb.LoadCompiledFunctionRequest{
		SessionId:  req.GetSessionId(),
		Name:       req.GetName(),
		Model:      model,
		PackageKey: key,
	}
	resp, err := client.LoadCompiledFunction(ctx, fwd)
	if err != nil {
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	klog.FromContext(ctx).Info(
		"Loaded compiled package into TensorWorker session",
		"session_id", req.GetSessionId(),
		"package_key", key,
		"model", model,
		"handle", resp.GetHandle(),
		"num_inputs", resp.GetNumInputs(),
		"num_outputs", resp.GetNumOutputs(),
	)
	return resp, nil
}

// CallFunction forwards a function invocation directly to the session's backend worker.
func (s *Server) CallFunction(ctx context.Context, req *pb.CallFunctionRequest) (*pb.CallFunctionResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.CallFunction(ctx, req)
	if err != nil {
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	return resp, nil
}

// FreeFunctions forwards function handle release directly to the session's backend worker.
func (s *Server) FreeFunctions(ctx context.Context, req *pb.FreeFunctionsRequest) (*pb.FreeFunctionsResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.FreeFunctions(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.deleteWorkerSession(ctx, req.GetSessionId())
		}
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	return resp, nil
}

// GetSessionStats forwards per-function execution statistics and handle
// occupancy queries to the session's backend TensorWorker. Routed serving
// sessions ("modelKey:backendSessionID") dispatch directly to the serving
// executor endpoint, while interactive sessions route through
// workerClientForSession.
func (s *Server) GetSessionStats(ctx context.Context, req *pb.GetSessionStatsRequest) (*pb.GetSessionStatsResponse, error) {
	sessionID := req.GetSessionId()
	if sessionID == "" {
		return nil, status.Error(codes.InvalidArgument, "session_id is required")
	}
	if modelKey, backendSessionID, hasSep := strings.Cut(sessionID, ":"); hasSep {
		return s.getServingSessionStats(ctx, sessionID, modelKey, backendSessionID)
	}
	client, sess, err := s.workerClientForSession(ctx, sessionID)
	if err != nil {
		return nil, err
	}
	resp, err := client.GetSessionStats(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.deleteWorkerSession(ctx, sessionID)
		}
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	return resp, nil
}

func (s *Server) getServingSessionStats(ctx context.Context, sessionID, modelKey, backendSessionID string) (*pb.GetSessionStatsResponse, error) {
	if modelKey == "" || backendSessionID == "" {
		return nil, status.Errorf(codes.NotFound, "session %q not found", sessionID)
	}
	endpoint := s.servingEndpointForKey(modelKey)
	if endpoint == "" {
		return nil, status.Errorf(codes.NotFound, "session %q not found", sessionID)
	}
	conn, err := s.executorConn(endpoint)
	if err != nil {
		return nil, err
	}
	resp, err := pb.NewTensorWorkerClient(conn).GetSessionStats(ctx, &pb.GetSessionStatsRequest{
		SessionId: backendSessionID,
	})
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.removeInstanceSession(modelKey, backendSessionID)
		}
		return nil, err
	}
	if s.reconciler != nil && !s.isExternalModel(modelKey) {
		s.reconciler.Touch(modelKey)
	}
	resp.SessionId = sessionID
	return resp, nil
}

// LoadModelWeights resolves a modelstore artifact's safetensors weight blobs,
// stages them on the session's worker host via vxpu-agent StageBlobs, and
// forwards the staged blob descriptors to TensorWorker without transferring
// weight bytes through the client RPC or router.
func (s *Server) LoadModelWeights(ctx context.Context, req *pb.LoadModelWeightsRequest) (*pb.LoadModelWeightsResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	artifact := strings.TrimSpace(req.GetArtifact())
	if artifact == "" {
		return nil, status.Error(codes.InvalidArgument, "artifact is required")
	}
	if len(req.GetBlobs()) > 0 {
		return nil, status.Error(codes.InvalidArgument, "blobs must not be set on router requests; specify artifact")
	}
	if s.weightStore == nil {
		return nil, status.Error(codes.FailedPrecondition, "modelstore is not configured on router")
	}

	_, repo, tag, err := parseOCIArtifactRef(artifact)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}

	blobs, err := s.resolveModelWeightBlobs(ctx, artifact, repo, tag, req.GetTensorNames())
	if err != nil {
		return nil, err
	}

	shas := make([]string, 0, len(blobs))
	seen := make(map[string]bool, len(blobs))
	for _, b := range blobs {
		if !seen[b.GetSha256()] {
			seen[b.GetSha256()] = true
			shas = append(shas, b.GetSha256())
		}
	}

	agentConn, err := s.agentConn(sess.agentHost)
	if err != nil {
		return nil, err
	}
	if _, err := pb.NewAgentClient(agentConn).StageBlobs(ctx, &pb.StageBlobsRequest{Names: shas}); err != nil {
		return nil, status.Errorf(status.Code(err), "staging weights for %q: %s", artifact, status.Convert(err).Message())
	}

	fwd := &pb.LoadModelWeightsRequest{
		SessionId:   req.GetSessionId(),
		Artifact:    artifact,
		TensorNames: req.GetTensorNames(),
		Blobs:       blobs,
	}
	resp, err := client.LoadModelWeights(ctx, fwd)
	if err != nil {
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	klog.FromContext(ctx).Info(
		"Loaded modelstore weights into TensorWorker session",
		"session_id", req.GetSessionId(),
		"artifact", artifact,
		"blobs", len(blobs),
		"tensors", len(resp.GetWeights()),
	)
	return resp, nil
}

// resolveModelWeightBlobs reads an artifact's OCI manifest from modelstore and
// returns the staged safetensors WeightBlob descriptors required for tensorNames.
func (s *Server) resolveModelWeightBlobs(
	ctx context.Context,
	artifact, repo, tag string,
	tensorNames []string,
) ([]*pb.WeightBlob, error) {
	manifest, err := s.weightStore.GetManifest(ctx, repo, tag)
	if errors.Is(err, weightstore.ErrNotFound) {
		return nil, status.Errorf(codes.NotFound, "artifact %q not found in modelstore", artifact)
	}
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "fetching manifest for %q: %v", artifact, err)
	}

	byFilename := make(map[string]string)
	var indexDigest, vxpuManifestDigest string
	for _, layer := range manifest.Layers {
		title := layer.Annotations["org.opencontainers.image.title"]
		switch {
		case strings.HasSuffix(title, ".safetensors"):
			sha, ok := parseSHA256Digest(layer.Digest)
			if !ok {
				return nil, status.Errorf(codes.FailedPrecondition, "artifact %q layer %q has invalid digest %q", artifact, title, layer.Digest)
			}
			byFilename[title] = sha
		case title == "model.safetensors.index.json":
			indexDigest = layer.Digest
		case title == "manifest.json":
			vxpuManifestDigest = layer.Digest
		}
	}

	if len(byFilename) > 0 {
		return s.selectSafetensorsLayers(ctx, artifact, repo, byFilename, indexDigest, tensorNames)
	}
	if vxpuManifestDigest != "" {
		return s.selectVXPUManifestBlobs(ctx, artifact, repo, vxpuManifestDigest, tensorNames)
	}
	return nil, status.Errorf(codes.FailedPrecondition, "artifact %q contains no safetensors weight blobs", artifact)
}

func (s *Server) selectSafetensorsLayers(
	ctx context.Context,
	artifact, repo string,
	byFilename map[string]string,
	indexDigest string,
	tensorNames []string,
) ([]*pb.WeightBlob, error) {
	selected := byFilename
	if indexDigest != "" {
		data, err := s.weightStore.FetchBlob(ctx, repo, indexDigest)
		if err != nil {
			return nil, status.Errorf(codes.Unavailable, "fetching safetensors index for %q: %v", artifact, err)
		}
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(data, &idx); err != nil {
			return nil, status.Errorf(codes.FailedPrecondition, "parsing safetensors index for %q: %v", artifact, err)
		}
		if len(idx.WeightMap) > 0 {
			selected = make(map[string]string)
			addShard := func(shard string) error {
				if _, already := selected[shard]; already {
					return nil
				}
				sha, ok := byFilename[shard]
				if !ok {
					return status.Errorf(codes.FailedPrecondition, "artifact %q index references missing shard %q", artifact, shard)
				}
				selected[shard] = sha
				return nil
			}
			if len(tensorNames) > 0 {
				for _, name := range tensorNames {
					shard, ok := idx.WeightMap[name]
					if !ok {
						return nil, status.Errorf(codes.NotFound, "tensor %q not found in artifact %q", name, artifact)
					}
					if err := addShard(shard); err != nil {
						return nil, err
					}
				}
			} else {
				for _, shard := range idx.WeightMap {
					if err := addShard(shard); err != nil {
						return nil, err
					}
				}
			}
		}
	}
	blobs := make([]*pb.WeightBlob, 0, len(selected))
	for filename, sha := range selected {
		blobs = append(blobs, &pb.WeightBlob{Sha256: sha, Filename: filename})
	}
	return sortWeightBlobs(blobs), nil
}

func (s *Server) selectVXPUManifestBlobs(
	ctx context.Context,
	artifact, repo, manifestDigest string,
	tensorNames []string,
) ([]*pb.WeightBlob, error) {
	data, err := s.weightStore.FetchBlob(ctx, repo, manifestDigest)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "fetching manifest.json for %q: %v", artifact, err)
	}
	var wm struct {
		Files map[string]struct {
			Name string `json:"name"`
		} `json:"files"`
		Tensors map[string]struct {
			FileSHA256 string `json:"file_sha256"`
		} `json:"tensors"`
	}
	if err := json.Unmarshal(data, &wm); err != nil {
		return nil, status.Errorf(codes.FailedPrecondition, "parsing manifest.json for %q: %v", artifact, err)
	}

	selected := make(map[string]string)
	if len(tensorNames) > 0 && len(wm.Tensors) > 0 {
		for _, name := range tensorNames {
			t, ok := wm.Tensors[name]
			if !ok {
				return nil, status.Errorf(codes.NotFound, "tensor %q not found in artifact %q", name, artifact)
			}
			if !isValidSHA256Hex(t.FileSHA256) {
				return nil, status.Errorf(codes.FailedPrecondition, "artifact %q tensor %q has invalid file_sha256 %q", artifact, name, t.FileSHA256)
			}
			filename := wm.Files[t.FileSHA256].Name
			if filename == "" {
				filename = t.FileSHA256
			}
			selected[t.FileSHA256] = filename
		}
	} else {
		for sha, info := range wm.Files {
			if !isValidSHA256Hex(sha) {
				return nil, status.Errorf(codes.FailedPrecondition, "artifact %q manifest has invalid file sha256 %q", artifact, sha)
			}
			filename := info.Name
			if filename == "" {
				filename = sha
			}
			selected[sha] = filename
		}
	}
	if len(selected) == 0 {
		return nil, status.Errorf(codes.FailedPrecondition, "artifact %q contains no safetensors weight blobs", artifact)
	}
	blobs := make([]*pb.WeightBlob, 0, len(selected))
	for sha, filename := range selected {
		blobs = append(blobs, &pb.WeightBlob{Sha256: sha, Filename: filename})
	}
	return sortWeightBlobs(blobs), nil
}

func sortWeightBlobs(blobs []*pb.WeightBlob) []*pb.WeightBlob {
	sort.Slice(blobs, func(i, j int) bool {
		if blobs[i].Filename != blobs[j].Filename {
			return blobs[i].Filename < blobs[j].Filename
		}
		return blobs[i].Sha256 < blobs[j].Sha256
	})
	return blobs
}

func parseSHA256Digest(digest string) (string, bool) {
	sha, ok := strings.CutPrefix(digest, "sha256:")
	if !ok || !isValidSHA256Hex(sha) {
		return "", false
	}
	return sha, true
}

func isValidSHA256Hex(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

type validatedSaveRequest struct {
	repo            string
	storeRepo       string
	tag             string
	weightsFilename string
	baseArtifact    string
	annotations     map[string]string
	explicitPaths   map[string]bool
	allPaths        []string
}

// SaveModelWeights validates the target artifact and metadata, resolves any
// inherited non-weight layers from base_artifact, asks TensorWorker to export
// and upload the safetensors blob directly to modelstore, uploads any bundled
// metadata files, and publishes the OCI weights manifest.
func (s *Server) SaveModelWeights(ctx context.Context, req *pb.SaveModelWeightsRequest) (*pb.SaveModelWeightsResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	if s.weightStore == nil {
		return nil, status.Error(codes.FailedPrecondition, "modelstore is not configured on router")
	}
	v, err := validateSaveModelWeightsRequest(req)
	if err != nil {
		return nil, err
	}
	var inherited []weightstore.Layer
	if v.baseArtifact != "" {
		inherited, err = s.resolveInheritedBaseLayers(ctx, v.baseArtifact, v.weightsFilename, v.explicitPaths)
		if err != nil {
			return nil, err
		}
		allPaths := append(append([]string(nil), v.allPaths...), layerTitles(inherited)...)
		if err := checkPathConflicts(allPaths); err != nil {
			return nil, err
		}
	}

	workerResp, err := client.SaveModelWeights(ctx, &pb.SaveModelWeightsRequest{
		SessionId:           req.GetSessionId(),
		Artifact:            v.storeRepo + ":" + v.tag,
		Tensors:             req.GetTensors(),
		SafetensorsMetadata: req.GetSafetensorsMetadata(),
	})
	if err != nil {
		return nil, err
	}
	if _, ok := parseSHA256Digest(workerResp.GetWeightsDigest()); !ok || workerResp.GetWeightsBytes() == 0 {
		return nil, status.Errorf(codes.Internal, "worker returned invalid weights blob metadata (%q, %d bytes)", workerResp.GetWeightsDigest(), workerResp.GetWeightsBytes())
	}

	layers, err := s.assemblePublishedLayers(ctx, v, workerResp, req.GetFiles(), inherited)
	if err != nil {
		return nil, err
	}
	commit, digest, totalBytes, err := s.weightStore.PublishWeightsArtifact(ctx, v.repo, v.tag, layers, v.annotations)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "publishing manifest for %s:%s: %v", v.storeRepo, v.tag, err)
	}
	sess.touch(s.workerSessionNowTime())
	klog.FromContext(ctx).Info(
		"Saved TensorWorker weights to modelstore",
		"session_id", req.GetSessionId(),
		"artifact", v.storeRepo+":"+v.tag,
		"commit", commit,
		"tensors", workerResp.GetTensorCount(),
		"total_bytes", totalBytes,
	)
	return &pb.SaveModelWeightsResponse{
		Artifact:      v.storeRepo + ":" + v.tag,
		Digest:        digest,
		Commit:        commit,
		TensorCount:   workerResp.GetTensorCount(),
		TotalBytes:    uint64(totalBytes),
		WeightsDigest: workerResp.GetWeightsDigest(),
		WeightsBytes:  workerResp.GetWeightsBytes(),
	}, nil
}

func parseOCIArtifactRef(ref string) (repo, storeRepo, tag string, err error) {
	repo, tag, err = weightstore.ParseArtifactRef(ref)
	if err != nil {
		return "", "", "", err
	}
	storeRepo = weightstore.RepositoryName(repo)
	if !weightstore.ValidRepositoryName(storeRepo) {
		return "", "", "", fmt.Errorf("invalid modelstore repository name %q", repo)
	}
	if !weightstore.ValidTag(tag) {
		return "", "", "", fmt.Errorf("invalid modelstore tag %q", tag)
	}
	return repo, storeRepo, tag, nil
}

func validateSaveModelWeightsRequest(req *pb.SaveModelWeightsRequest) (*validatedSaveRequest, error) {
	artifact := strings.TrimSpace(req.GetArtifact())
	if artifact == "" {
		return nil, status.Error(codes.InvalidArgument, "artifact is required")
	}
	repo, storeRepo, tag, err := parseOCIArtifactRef(artifact)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	if weightstore.IsInternalRepository(storeRepo) {
		return nil, status.Errorf(codes.InvalidArgument, "cannot publish model weights to internal repository %q", storeRepo)
	}
	if len(req.GetTensors()) == 0 {
		return nil, status.Error(codes.InvalidArgument, "tensors is required")
	}
	seenTensors := make(map[string]bool, len(req.GetTensors()))
	for _, entry := range req.GetTensors() {
		name := entry.GetName()
		if name == "" || name == "__metadata__" {
			return nil, status.Errorf(codes.InvalidArgument, "invalid tensor name %q", name)
		}
		if entry.GetHandle() == 0 {
			return nil, status.Errorf(codes.InvalidArgument, "tensor %q handle must be non-zero", name)
		}
		if seenTensors[name] {
			return nil, status.Errorf(codes.InvalidArgument, "duplicate tensor name %q", name)
		}
		seenTensors[name] = true
	}

	weightsFilename := strings.TrimSpace(req.GetWeightsFilename())
	if weightsFilename == "" {
		weightsFilename = "model.safetensors"
	}
	if !isSafeRelativePath(weightsFilename) || !strings.HasSuffix(weightsFilename, ".safetensors") {
		return nil, status.Errorf(codes.InvalidArgument, "invalid weights_filename %q: expected a relative .safetensors path", weightsFilename)
	}

	explicitPaths := make(map[string]bool, len(req.GetFiles()))
	allPaths := make([]string, 0, len(req.GetFiles())+1)
	allPaths = append(allPaths, weightsFilename)
	for _, f := range req.GetFiles() {
		p := f.GetPath()
		if !isSafeRelativePath(p) {
			return nil, status.Errorf(codes.InvalidArgument, "invalid file path %q", p)
		}
		if isReservedWeightPath(p) {
			return nil, status.Errorf(codes.InvalidArgument, "file path %q is reserved for weight and manifest files", p)
		}
		explicitPaths[p] = true
		allPaths = append(allPaths, p)
	}
	if err := checkPathConflicts(allPaths); err != nil {
		return nil, err
	}
	if _, err := validateAnnotations(req.GetSafetensorsMetadata(), "safetensors_metadata", false); err != nil {
		return nil, err
	}
	annotations, err := validateAnnotations(req.GetAnnotations(), "annotations", true)
	if err != nil {
		return nil, err
	}
	return &validatedSaveRequest{
		repo:            repo,
		storeRepo:       storeRepo,
		tag:             tag,
		weightsFilename: weightsFilename,
		baseArtifact:    strings.TrimSpace(req.GetBaseArtifact()),
		annotations:     annotations,
		explicitPaths:   explicitPaths,
		allPaths:        allPaths,
	}, nil
}

func (s *Server) assemblePublishedLayers(
	ctx context.Context,
	v *validatedSaveRequest,
	workerResp *pb.SaveModelWeightsResponse,
	files []*pb.ArtifactFile,
	inherited []weightstore.Layer,
) ([]weightstore.Layer, error) {
	layers := make([]weightstore.Layer, 0, 1+len(files)+len(inherited))
	layers = append(layers, weightstore.Layer{
		MediaType:   weightstore.MediaTypeFile,
		Digest:      workerResp.GetWeightsDigest(),
		Size:        int64(workerResp.GetWeightsBytes()),
		Annotations: map[string]string{weightstore.AnnotationTitle: v.weightsFilename},
	})
	for _, f := range files {
		digest, err := s.weightStore.PutBlob(ctx, v.storeRepo, f.GetData())
		if err != nil {
			return nil, status.Errorf(codes.Unavailable, "uploading %q to modelstore: %v", f.GetPath(), err)
		}
		layers = append(layers, weightstore.Layer{
			MediaType:   weightstore.MediaTypeFile,
			Digest:      digest,
			Size:        int64(len(f.GetData())),
			Annotations: map[string]string{weightstore.AnnotationTitle: f.GetPath()},
		})
	}
	return append(layers, inherited...), nil
}

func (s *Server) resolveInheritedBaseLayers(
	ctx context.Context,
	baseArtifact, weightsFilename string,
	explicitPaths map[string]bool,
) ([]weightstore.Layer, error) {
	_, baseStoreRepo, baseTag, err := parseOCIArtifactRef(baseArtifact)
	if err != nil {
		return nil, status.Errorf(codes.InvalidArgument, "base_artifact: %v", err)
	}
	manifest, err := s.weightStore.GetManifest(ctx, baseStoreRepo, baseTag)
	if errors.Is(err, weightstore.ErrNotFound) {
		return nil, status.Errorf(codes.NotFound, "base_artifact %q not found in modelstore", baseArtifact)
	}
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "fetching manifest for base_artifact %q: %v", baseArtifact, err)
	}

	seen := make(map[string]bool)
	var layers []weightstore.Layer
	for _, layer := range manifest.Layers {
		title := layer.Annotations[weightstore.AnnotationTitle]
		if title == "" || title == weightsFilename || isReservedWeightPath(title) ||
			explicitPaths[title] || seen[title] {
			continue
		}
		if !isSafeRelativePath(title) {
			continue
		}
		if _, ok := parseSHA256Digest(layer.Digest); !ok {
			return nil, status.Errorf(codes.FailedPrecondition, "base_artifact %q layer %q has invalid digest %q", baseArtifact, title, layer.Digest)
		}
		if layer.Size < 0 {
			return nil, status.Errorf(codes.FailedPrecondition, "base_artifact %q layer %q has negative size %d", baseArtifact, title, layer.Size)
		}
		mediaType := layer.MediaType
		if mediaType == "" {
			mediaType = weightstore.MediaTypeFile
		}
		seen[title] = true
		layers = append(layers, weightstore.Layer{
			MediaType:   mediaType,
			Digest:      layer.Digest,
			Size:        layer.Size,
			Annotations: map[string]string{weightstore.AnnotationTitle: title},
		})
	}
	return layers, nil
}

func layerTitles(layers []weightstore.Layer) []string {
	titles := make([]string, len(layers))
	for i, l := range layers {
		titles[i] = l.Annotations[weightstore.AnnotationTitle]
	}
	return titles
}

func isReservedWeightPath(p string) bool {
	return p == "manifest.json" ||
		strings.HasSuffix(p, ".safetensors") ||
		strings.HasSuffix(p, ".safetensors.index.json")
}

func isSafeRelativePath(p string) bool {
	if p == "" || strings.HasPrefix(p, "/") || strings.Contains(p, "\\") || strings.ContainsRune(p, 0) {
		return false
	}
	for _, seg := range strings.Split(p, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return false
		}
	}
	return true
}

// checkPathConflicts rejects duplicate paths and paths where one file is a
// directory prefix of another (for example "dir" and "dir/file.json").
func checkPathConflicts(paths []string) error {
	files := make(map[string]bool, len(paths))
	dirs := make(map[string]bool)
	for _, p := range paths {
		if files[p] {
			return status.Errorf(codes.InvalidArgument, "duplicate artifact path %q", p)
		}
		if dirs[p] {
			return status.Errorf(codes.InvalidArgument, "artifact path %q conflicts with directory prefix", p)
		}
		for idx := strings.IndexByte(p, '/'); idx >= 0; {
			prefix := p[:idx]
			if files[prefix] {
				return status.Errorf(codes.InvalidArgument, "artifact path %q conflicts with file %q", p, prefix)
			}
			dirs[prefix] = true
			next := strings.IndexByte(p[idx+1:], '/')
			if next < 0 {
				break
			}
			idx += 1 + next
		}
		files[p] = true
	}
	return nil
}

func validateAnnotations(items []*pb.ArtifactAnnotation, fieldName string, forbidHubKeys bool) (map[string]string, error) {
	out := make(map[string]string, len(items))
	for _, item := range items {
		k := item.GetKey()
		if k == "" {
			return nil, status.Errorf(codes.InvalidArgument, "%s key must not be empty", fieldName)
		}
		if _, dup := out[k]; dup {
			return nil, status.Errorf(codes.InvalidArgument, "duplicate %s key %q", fieldName, k)
		}
		if forbidHubKeys && strings.HasPrefix(k, "vnd.gke-labs.huggingface.") {
			return nil, status.Errorf(codes.InvalidArgument, "%s key %q is reserved for modelstore identity", fieldName, k)
		}
		out[k] = item.GetValue()
	}
	return out, nil
}
