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
	"io"
	"maps"
	"net"
	"regexp"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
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

	// defaultWeightImportPoll is how often LoadModelWeights polls modelstore
	// while waiting for an auto-triggered Hub import to reach Ready.
	defaultWeightImportPoll = 500 * time.Millisecond

	// defaultWeightStageChunkSize is the maximum number of weight shard blobs
	// staged and loaded together in one StageBlobs and LoadModelWeights batch.
	defaultWeightStageChunkSize = 2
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

	// deviceProperties holds optional CUDA device properties reported by CreateSession.
	deviceProperties *pb.DeviceProperties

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

	// servingModelKey is the serving instance key when this session is
	// co-located on a model-serving pod, or empty for standalone worker pods.
	servingModelKey string

	// lastUsedUnixNano stores the Unix nanoseconds of the last observed RPC activity.
	lastUsedUnixNano atomic.Int64
}

func servingModelKeyFromPodName(podName string) string {
	mid, ok := strings.CutPrefix(podName, "vxpu-executor-")
	if !ok || mid == "" {
		return ""
	}
	if _, isPool := parseWorkerPoolModelID(mid); isPool {
		return ""
	}
	if strings.HasPrefix(mid, workerPodID+"-") {
		return ""
	}
	return mid
}

func newWorkerSession(endpoint, agentHost, podName, device string, keepAlive time.Duration, createdAt, lastUsedAt time.Time) *workerSession {
	sess := &workerSession{
		endpoint:        endpoint,
		agentHost:       agentHost,
		podName:         podName,
		device:          device,
		keepAlive:       keepAlive,
		createdAt:       createdAt,
		servingModelKey: servingModelKeyFromPodName(podName),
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
		if t.podName == "" && singlePodFallback && !s.isExternal(t.endpoint) {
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
		s.releaseSessionState(sid)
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

// servingWorkerTarget describes a live single-host serving pod's unified
// Executor/TensorWorker endpoint for co-located TensorWorker routing.
type servingWorkerTarget struct {
	// modelKey is the serving instance key.
	modelKey string
	// endpoint is the unified Executor/TensorWorker gRPC address (host:port).
	endpoint string
	// agentHost is the pod IP or local-agent address supervising the unified runtime, or empty for external executors.
	agentHost string
	// podName is the Kubernetes Pod hosting the serving runtime, or empty for local-agent or external executors.
	podName string
	// servingFallback reports whether the serving pod is currently on an eager fallback plan.
	servingFallback bool
	// isLocalAgent reports whether the serving pod runs on the router's local agent.
	isLocalAgent bool
	// placement is the resolved Kubernetes pod placement, or empty for unmanaged external executors.
	placement Placement
}

func (t servingWorkerTarget) isUnmanaged() bool {
	return t.isLocalAgent || t.agentHost == ""
}

func (t servingWorkerTarget) reservationKey() string {
	if t.podName != "" {
		return t.podName
	}
	if t.isLocalAgent {
		return t.agentHost
	}
	return t.endpoint
}

func servingTargetFromSnapshot(snap InstanceSnapshot, localAgent string, hasK8s bool) servingWorkerTarget {
	agentHost := snap.AgentHost
	if agentHost == "" {
		if localAgent != "" {
			agentHost = localAgent
		} else {
			host, _, err := net.SplitHostPort(snap.Endpoint)
			if err != nil {
				agentHost = snap.Endpoint
			} else {
				agentHost = host
			}
		}
	}
	var podName string
	if localAgent == "" && hasK8s {
		podName = executorPodName(snap.Key)
	}
	return servingWorkerTarget{
		modelKey:        snap.Key,
		endpoint:        snap.Endpoint,
		agentHost:       agentHost,
		podName:         podName,
		servingFallback: snap.Status.ServingFallback,
		isLocalAgent:    localAgent != "",
		placement:       snap.Placement,
	}
}

func (s *Server) servingTargetForKey(modelKey string) (servingWorkerTarget, bool) {
	if modelKey == "" {
		return servingWorkerTarget{}, false
	}
	s.mu.RLock()
	extAddr, isExt := s.modelEndpoint[modelKey]
	extState := s.models[modelKey]
	localAgent, hasK8s := s.localAgent, s.clientset != nil
	s.mu.RUnlock()

	if isExt {
		if extState.standing != standingPassed || extAddr == "" {
			return servingWorkerTarget{}, false
		}
		return servingWorkerTarget{modelKey: modelKey, endpoint: extAddr}, true
	}
	if s.reconciler == nil {
		return servingWorkerTarget{}, false
	}
	snap, ok := s.reconciler.Instance(modelKey)
	if !ok || snap.Status.Phase != InstancePhasePassed || snap.Endpoint == "" {
		return servingWorkerTarget{}, false
	}
	return servingTargetFromSnapshot(snap, localAgent, hasK8s), true
}

func (s *Server) resolveServingTargetsByModel(targetModel string) []servingWorkerTarget {
	var snaps []InstanceSnapshot
	if s.reconciler != nil {
		snaps = s.reconciler.Snapshot()
	}
	s.mu.RLock()
	keyModel := maps.Clone(s.keyModel)
	modelEndpoints := maps.Clone(s.modelEndpoint)
	modelStates := maps.Clone(s.models)
	localAgent, hasK8s := s.localAgent, s.clientset != nil
	s.mu.RUnlock()

	var ready []servingWorkerTarget
	for _, snap := range snaps {
		if snap.Key != targetModel && !strings.EqualFold(snap.Model, targetModel) && !strings.EqualFold(keyModel[snap.Key].Model, targetModel) {
			continue
		}
		if snap.Status.Phase != InstancePhasePassed || snap.Status.Upgrading || snap.Endpoint == "" || len(snap.Endpoints) > 1 {
			continue
		}
		ready = append(ready, servingTargetFromSnapshot(snap, localAgent, hasK8s))
	}
	for key, ep := range modelEndpoints {
		if key != targetModel && !strings.EqualFold(keyModel[key].Model, targetModel) {
			continue
		}
		if modelStates[key].standing != standingPassed || ep == "" {
			continue
		}
		ready = append(ready, servingWorkerTarget{modelKey: key, endpoint: ep})
	}
	slices.SortFunc(ready, func(a, b servingWorkerTarget) int {
		if a.servingFallback != b.servingFallback {
			if !a.servingFallback {
				return -1
			}
			return 1
		}
		return cmp.Or(cmp.Compare(a.modelKey, b.modelKey), cmp.Compare(a.endpoint, b.endpoint))
	})
	return ready
}

// resolvedWorkerSession identifies the backend TensorWorker connection and
// session metadata for either an interactive/co-located session or a direct
// routed serving session ("modelKey:backendSessionID").
type resolvedWorkerSession struct {
	// client is the pooled TensorWorkerClient for the resolved pod.
	client pb.TensorWorkerClient
	// session is the tracked interactive/co-located workerSession, or nil for routed serving sessions.
	session *workerSession
	// backendSessionID is the unwrapped session ID expected by the backend TensorWorker.
	backendSessionID string
	// agentHost is the supervising vxpu-agent host, or empty for external executors.
	agentHost string
	// endpoint is the backend TensorWorker gRPC address for this session.
	endpoint string
	// servingModelKey is the serving instance key to touch on RPC activity, if any.
	servingModelKey string
	// device is the target worker device string (for example "cuda:0" or "cpu"), or empty when unknown.
	device string
	// deviceProperties holds optional CUDA device properties reported at CreateSession time.
	deviceProperties *pb.DeviceProperties
	// isServingSession reports whether the caller passed a routed "modelKey:backendSessionID".
	isServingSession bool
}

func (r resolvedWorkerSession) touch(s *Server) {
	if r.session != nil {
		r.session.touch(s.workerSessionNowTime())
	}
	if s.reconciler != nil && r.servingModelKey != "" && !s.isExternalModel(r.servingModelKey) {
		s.reconciler.Touch(r.servingModelKey)
	}
}

func (r resolvedWorkerSession) onNotFound(ctx context.Context, s *Server, sessionID string) {
	s.speculativeLoops.forgetSession(sessionID)
	s.functionPlans.forgetSession(sessionID)
	s.planFeedback.forgetSession(sessionID)
	s.pagedKV.forgetSession(sessionID)
	if r.isServingSession {
		s.removeInstanceSession(r.servingModelKey, r.backendSessionID)
		return
	}
	s.deleteWorkerSession(ctx, sessionID)
}

// resolveWorkerSession resolves the pooled TensorWorkerClient for either an
// interactive/co-located session ID or a routed serving session ID
// ("modelKey:backendSessionID") returned by Executor.NewSession.
func (s *Server) resolveWorkerSession(ctx context.Context, sessionID string) (resolvedWorkerSession, error) {
	if sessionID == "" {
		return resolvedWorkerSession{}, status.Error(codes.InvalidArgument, "session_id is required")
	}
	if modelKey, backendSessionID, hasSep := strings.Cut(sessionID, ":"); hasSep {
		if modelKey == "" || backendSessionID == "" {
			return resolvedWorkerSession{}, status.Errorf(codes.NotFound, "session %q not found", sessionID)
		}
		target, ok := s.servingTargetForKey(modelKey)
		if !ok {
			return resolvedWorkerSession{}, status.Errorf(codes.NotFound, "session %q not found", sessionID)
		}
		conn, err := s.workerConn(target.endpoint)
		if err != nil {
			return resolvedWorkerSession{}, err
		}
		return resolvedWorkerSession{
			client:           pb.NewTensorWorkerClient(conn),
			backendSessionID: backendSessionID,
			agentHost:        target.agentHost,
			endpoint:         target.endpoint,
			servingModelKey:  target.modelKey,
			device:           s.servingTargetDevice(ctx, target),
			isServingSession: true,
		}, nil
	}
	sess, ok := s.workerSessions.Get(sessionID)
	if !ok {
		sess, ok = s.lookupWorkerSessionFromStore(ctx, sessionID)
		if !ok {
			return resolvedWorkerSession{}, status.Errorf(codes.NotFound, "session %q not found", sessionID)
		}
	}
	conn, err := s.workerConn(sess.endpoint)
	if err != nil {
		return resolvedWorkerSession{}, err
	}
	return resolvedWorkerSession{
		client:           pb.NewTensorWorkerClient(conn),
		session:          sess,
		backendSessionID: sessionID,
		agentHost:        sess.agentHost,
		endpoint:         sess.endpoint,
		servingModelKey:  sess.servingModelKey,
		device:           sess.device,
		deviceProperties: sess.deviceProperties,
	}, nil
}

func (s *Server) tryReserveServingPod(ctx context.Context, reqDevice, reqFamily, targetModel string) (servingWorkerTarget, string, bool) {
	for _, target := range s.resolveServingTargetsByModel(targetModel) {
		if reserveKey, ok := s.tryReserveServingWorkerSlot(ctx, target, reqDevice, reqFamily); ok {
			return target, reserveKey, true
		}
	}
	return servingWorkerTarget{}, "", false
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

// CreateSession places a TensorWorker session on a ready serving pod matching
// the optional advisory req.Model hint when device-compatible and within
// capacity, or falls back to a compatible standalone worker pool (or local
// agent) and records the session-to-worker mapping. When req.Device specifies
// a multi-rank tensor-parallel device such as "cuda:tp=2", CreateSession opens
// one backend session per rank and registers a TPSessionGroup.
func (s *Server) CreateSession(ctx context.Context, req *pb.CreateSessionRequest) (*pb.CreateSessionResponse, error) {
	if baseDevice, worldSize, isTP, err := parseTPDevice(req.GetDevice()); err != nil {
		return nil, err
	} else if isTP {
		return s.createTPSession(ctx, req, baseDevice, worldSize)
	}
	log := klog.FromContext(ctx)
	var (
		reserveKey      string
		agentHost       string
		endpoint        string
		podName         string
		servingModelKey string
		colocated       bool
	)
	if hint := strings.TrimSpace(req.GetModel()); hint != "" {
		reqFamily, err := parseRequestedDevice(req.GetDevice())
		if err != nil {
			return nil, err
		}
		if target, rKey, ok := s.tryReserveServingPod(ctx, req.GetDevice(), reqFamily, hint); ok {
			reserveKey, agentHost, endpoint, podName, servingModelKey, colocated = rKey, target.agentHost, target.endpoint, target.podName, target.modelKey, true
		}
	}

	stage := workerResPreCreate
	var acceptGen uint64
	defer func() { s.releaseWorkerReservation(reserveKey, stage, acceptGen) }()

	if !colocated {
		placement := PlanPlacement(s.accelerator, 0)
		chosen, err := s.reserveWorkerPlacement(ctx, placement, req.GetDevice())
		if err != nil {
			return nil, err
		}
		reserveKey = chosen.reserveKey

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
		agentHost, endpoint = agentHosts[0], endpoints[0]
	}

	conn, err := s.workerConn(endpoint)
	if err != nil {
		return nil, err
	}

	callCtx, cancel := withDefaultTimeout(ctx, s.createWorkerTimeout())
	defer cancel()
	workerClient := pb.NewTensorWorkerClient(conn)
	var callOpts []grpc.CallOption
	if !colocated {
		callOpts = append(callOpts, grpc.WaitForReady(true))
	}
	resp, err := workerClient.CreateSession(callCtx, &pb.CreateSessionRequest{
		Device: req.GetDevice(),
		Mesh:   req.GetMesh(),
	}, callOpts...)
	if err != nil {
		if colocated {
			return nil, err
		}
		return nil, s.diagnoseWorkerCreateError(ctx, agentHost, endpoint, err)
	}
	sessionID := resp.GetSessionId()
	if sessionID == "" {
		return nil, status.Error(codes.Internal, "worker returned empty session_id")
	}

	// Transition the reservation once the backend worker accepts the session so
	// concurrent probes during persistWorkerSession do not double-count it.
	acceptGen = s.markWorkerReservationPendingPersist(reserveKey)
	stage = workerResPendingPersist

	now := s.workerSessionNowTime()
	sess := newWorkerSession(endpoint, agentHost, podName, resp.GetDevice(), s.effectiveWorkerSessionKeepAlive(), now, now)
	sess.deviceProperties = proto.CloneOf(resp.GetDeviceProperties())
	if servingModelKey != "" {
		sess.servingModelKey = servingModelKey
	}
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
	if colocated && agentHost != "" {
		s.recordWorkerEndpoint(ctx, agentHost, endpoint, podName)
	}

	s.commitWorkerSession(reserveKey, acceptGen, sessionID, sess)
	stage = workerResCommitted
	if s.reconciler != nil && servingModelKey != "" && !s.isExternalModel(servingModelKey) {
		s.reconciler.Touch(servingModelKey)
	}
	log.Info("Created TensorWorker session", "session_id", sessionID, "device", resp.GetDevice(), "endpoint", endpoint, "agent", agentHost, "pod", podName, "colocated", colocated)
	return resp, nil
}

// CloseSession forwards session closure to the backend worker and releases the
// router's session tracking. Closing an unknown session succeeds with zero
// freed tensors, while closing a routed serving session fails with
// FailedPrecondition.
func (s *Server) CloseSession(ctx context.Context, req *pb.CloseSessionRequest) (*pb.CloseSessionResponse, error) {
	sessionID := req.GetSessionId()
	if sessionID == "" {
		return nil, status.Error(codes.InvalidArgument, "session_id is required")
	}
	if tp, ok := s.tpSessions.Get(sessionID); ok {
		resp, err := tp.CloseSession(ctx, req)
		s.tpSessions.Delete(sessionID)
		return resp, err
	}
	if _, _, isServing := strings.Cut(sessionID, ":"); isServing {
		return nil, status.Errorf(codes.FailedPrecondition, "session %q is managed by the serving engine; close it through Executor", sessionID)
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
	workerClient := pb.NewTensorWorkerClient(conn)
	s.captureSessionStatsBeforeClose(ctx, sessionID, workerClient)
	resp, err := workerClient.CloseSession(ctx, req)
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

func forwardSessionRPC[Req proto.Message, Resp any](
	ctx context.Context,
	s *Server,
	sessionID string,
	req Req,
	setSessionID func(Req, string),
	evictOnNotFound bool,
	call func(pb.TensorWorkerClient, Req) (Resp, error),
) (Resp, error) {
	var zero Resp
	rs, err := s.resolveWorkerSession(ctx, sessionID)
	if err != nil {
		return zero, err
	}
	fwd := req
	if rs.isServingSession {
		fwd = proto.CloneOf(req)
		setSessionID(fwd, rs.backendSessionID)
	}
	resp, err := call(rs.client, fwd)
	if err != nil {
		if evictOnNotFound && status.Code(err) == codes.NotFound {
			rs.onNotFound(ctx, s, sessionID)
		}
		return zero, err
	}
	rs.touch(s)
	return resp, nil
}

// PutTensor forwards a tensor upload directly to the session's backend worker.
func (s *Server) PutTensor(ctx context.Context, req *pb.PutTensorRequest) (*pb.PutTensorResponse, error) {
	if tp, ok := s.tpSessions.Get(req.GetSessionId()); ok {
		return tp.PutTensor(ctx, req)
	}
	return forwardSessionRPC(ctx, s, req.GetSessionId(), req, func(r *pb.PutTensorRequest, sid string) { r.SessionId = sid }, true, func(c pb.TensorWorkerClient, r *pb.PutTensorRequest) (*pb.PutTensorResponse, error) {
		return c.PutTensor(ctx, r)
	})
}

// GetTensor forwards a tensor download directly to the session's backend worker.
func (s *Server) GetTensor(ctx context.Context, req *pb.GetTensorRequest) (*pb.GetTensorResponse, error) {
	sessionID := req.GetSessionId()
	if tp, ok := s.tpSessions.Get(sessionID); ok {
		return tp.GetTensor(ctx, req)
	}
	fwd := req
	refs, frees := collectBatchOpsHandles(req.GetPrefixOps())
	refs = append(refs, req.GetHandle())
	frees = append(frees, req.GetFreeHandles()...)
	commit, err := s.preparePagedKVUnary(ctx, sessionID, refs, frees, func(extra []uint64) {
		fwd = proto.CloneOf(fwd)
		fwd.FreeHandles = append(fwd.FreeHandles, extra...)
	})
	if err != nil {
		return nil, err
	}
	resp, err := forwardSessionRPC(ctx, s, sessionID, fwd, func(r *pb.GetTensorRequest, sid string) { r.SessionId = sid }, false, func(c pb.TensorWorkerClient, r *pb.GetTensorRequest) (*pb.GetTensorResponse, error) {
		return c.GetTensor(ctx, r)
	})
	if err != nil {
		return nil, err
	}
	if commit != nil {
		commit()
	}
	return resp, nil
}

// RunOp forwards an operator invocation directly to the session's backend worker.
func (s *Server) RunOp(ctx context.Context, req *pb.RunOpRequest) (*pb.RunOpResponse, error) {
	sessionID := req.GetSessionId()
	if tp, ok := s.tpSessions.Get(sessionID); ok {
		return tp.RunOp(ctx, req)
	}
	fwd := req
	var refs []uint64
	collectOpArgHandles(req.GetArgs(), req.GetKwargs(), &refs)
	commit, err := s.preparePagedKVUnary(ctx, sessionID, refs, req.GetFreeHandles(), func(extra []uint64) {
		fwd = proto.CloneOf(fwd)
		fwd.FreeHandles = append(fwd.FreeHandles, extra...)
	})
	if err != nil {
		return nil, err
	}
	resp, err := forwardSessionRPC(ctx, s, sessionID, fwd, func(r *pb.RunOpRequest, sid string) { r.SessionId = sid }, false, func(c pb.TensorWorkerClient, r *pb.RunOpRequest) (*pb.RunOpResponse, error) {
		return c.RunOp(ctx, r)
	})
	if err != nil {
		return nil, err
	}
	if commit != nil {
		commit()
	}
	return resp, nil
}

// RunOps forwards a batched operator invocation directly to the session's backend worker.
func (s *Server) RunOps(ctx context.Context, req *pb.RunOpsRequest) (*pb.RunOpsResponse, error) {
	sessionID := req.GetSessionId()
	if tp, ok := s.tpSessions.Get(sessionID); ok {
		return tp.RunOps(ctx, req)
	}
	fwd := req
	refs, frees := collectBatchOpsHandles(req.GetOps())
	frees = append(frees, req.GetFreeHandles()...)
	commit, err := s.preparePagedKVUnary(ctx, sessionID, refs, frees, func(extra []uint64) {
		fwd = proto.CloneOf(fwd)
		fwd.FreeHandles = append(fwd.FreeHandles, extra...)
	})
	if err != nil {
		return nil, err
	}
	resp, err := forwardSessionRPC(ctx, s, sessionID, fwd, func(r *pb.RunOpsRequest, sid string) { r.SessionId = sid }, false, func(c pb.TensorWorkerClient, r *pb.RunOpsRequest) (*pb.RunOpsResponse, error) {
		return c.RunOps(ctx, r)
	})
	if err != nil {
		return nil, err
	}
	if commit != nil {
		commit()
	}
	return resp, nil
}

// FreeTensors forwards tensor handle release directly to the session's backend worker.
func (s *Server) FreeTensors(ctx context.Context, req *pb.FreeTensorsRequest) (*pb.FreeTensorsResponse, error) {
	sessionID := req.GetSessionId()
	if tp, ok := s.tpSessions.Get(sessionID); ok {
		return tp.FreeTensors(ctx, req)
	}
	fwd := req
	var extraCount uint64
	commit, err := s.preparePagedKVUnary(ctx, sessionID, nil, req.GetHandles(), func(extra []uint64) {
		fwd = proto.CloneOf(fwd)
		fwd.Handles = append(fwd.Handles, extra...)
		extraCount = uint64(len(extra))
	})
	if err != nil {
		return nil, err
	}
	resp, err := forwardSessionRPC(ctx, s, sessionID, fwd, func(r *pb.FreeTensorsRequest, sid string) { r.SessionId = sid }, true, func(c pb.TensorWorkerClient, r *pb.FreeTensorsRequest) (*pb.FreeTensorsResponse, error) {
		return c.FreeTensors(ctx, r)
	})
	if err != nil {
		return nil, err
	}
	if commit != nil {
		commit()
		resp.FreedCount -= min(resp.FreedCount, extraCount)
	}
	return resp, nil
}

// Sync forwards a device synchronization barrier directly to the session's
// backend worker.
func (s *Server) Sync(ctx context.Context, req *pb.SyncRequest) (*pb.SyncResponse, error) {
	if tp, ok := s.tpSessions.Get(req.GetSessionId()); ok {
		return tp.Sync(ctx, req)
	}
	return forwardSessionRPC(ctx, s, req.GetSessionId(), req, func(r *pb.SyncRequest, sid string) { r.SessionId = sid }, true, func(c pb.TensorWorkerClient, r *pb.SyncRequest) (*pb.SyncResponse, error) {
		return c.Sync(ctx, r)
	})
}

// DefineFunction applies sound typed fusion rewrites when supported by the
// session's target worker hardware and forwards the function definition to the
// backend worker.
func (s *Server) DefineFunction(ctx context.Context, req *pb.DefineFunctionRequest) (*pb.DefineFunctionResponse, error) {
	sessionID := req.GetSessionId()
	if tp, ok := s.tpSessions.Get(sessionID); ok {
		return tp.DefineFunction(ctx, req)
	}
	rs, err := s.resolveWorkerSession(ctx, sessionID)
	if err != nil {
		return nil, err
	}
	fwd := req
	if rs.isServingSession {
		fwd = proto.CloneOf(req)
		fwd.SessionId = rs.backendSessionID
	}
	accel, hw := s.resolveRooflineHardware(rs)
	feedbackKey := planFeedbackKey{
		device:         planFeedbackDeviceKey(rs, accel),
		graphSignature: functionGraphSignature(fwd),
	}
	var (
		rewrites      []*pb.FunctionRewriteRuleInfo
		pagedPlan     *pagedKVFunctionPlan
		planVariant   = planVariantBaseline
		backoffReason string
	)
	if backedOff, reason := s.planFeedback.shouldBackoff(feedbackKey); backedOff {
		backoffReason = reason
		klog.FromContext(ctx).V(1).Info(
			"Backed off DefineFunction rewrites to baseline plan",
			"session_id", sessionID,
			"device", rs.device,
			"name", fwd.GetName(),
			"reason", reason,
		)
	} else {
		var (
			rewritten  *pb.DefineFunctionRequest
			postRules  []ssaRewriteRule
			usedRecipe bool
		)
		hbmBudget, hostRAMBudget := s.resolveAcceleratorMemoryBytes(rs), s.resolveHostMemoryBytes(rs)
		pageSize := s.pagedKVPageSize.Load()
		rewritten, rewrites, postRules, usedRecipe = applyStoredOptimizationRecipe(ctx, s.recipeStore.Load(), sessionID, fwd, rs.device, true, hbmBudget > 0)
		if usedRecipe {
			var postRewrites []*pb.FunctionRewriteRuleInfo
			rewritten, postRewrites, pagedPlan = rewriteDefineFunctionWithPagedKV(rewritten, rs.device, postRules, pageSize, hbmBudget, hostRAMBudget)
			rewrites = append(rewrites, postRewrites...)
		} else if pageSize > 0 {
			rewritten, rewrites, pagedPlan = rewriteDefineFunctionWithPagedKV(fwd, rs.device, activeRewriteRulesForDevice(rs.device, defaultRewriteRules), pageSize, hbmBudget, hostRAMBudget)
		} else {
			rewritten, rewrites = rewriteDefineFunctionForDevice(fwd, rs.device, hbmBudget, hostRAMBudget)
		}
		if len(rewrites) > 0 {
			if !usedRecipe {
				klog.FromContext(ctx).V(1).Info(
					"Fused DefineFunction op graph",
					"session_id", sessionID,
					"device", rs.device,
					"name", fwd.GetName(),
					"fused_ops", countRewrites(rewrites),
				)
			}
			fwd = rewritten
			planVariant = planVariantRewritten
		}
	}
	resp, err := rs.client.DefineFunction(ctx, fwd)
	if err != nil {
		if len(fwd.GetBoundInputHandles()) == 0 && status.Code(err) == codes.NotFound {
			rs.onNotFound(ctx, s, sessionID)
		}
		return nil, err
	}
	rs.touch(s)
	if pagedPlan != nil {
		s.pagedKV.registerFunction(sessionID, resp.GetHandle(), pagedPlan)
		resp.NumInputs = req.GetNumInputs()
	}
	s.recordDefinedFunctionPlan(sessionID, accel, hw, fwd, rewrites, resp.GetHandle(), feedbackKey, planVariant, backoffReason)
	if plan := firstSpeculativePlan(fwd.GetOps()); plan != nil {
		s.speculativeLoops.register(
			sessionID,
			resp.GetHandle(),
			int32(plan.GetMaxDraftDepth()),
			int32(plan.GetInitialDraftDepth()),
		)
	}
	if tracer := s.functionTracer.Load(); tracer != nil {
		s.recordDefineFunctionTrace(ctx, tracer, sessionID, rs, req, fwd, rewrites, resp)
	}
	return resp, nil
}

// workerPackageKeyPattern validates compiled package keys before staging or
// forwarding to TensorWorker, matching vxpu-agent's StagePackages validation.
var workerPackageKeyPattern = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$`)

// LoadCompiledFunction stages a compiled .pt2 graph package on the session's
// worker host via vxpu-agent StagePackages and loads it into the TensorWorker
// session as a callable function handle.
func (s *Server) LoadCompiledFunction(ctx context.Context, req *pb.LoadCompiledFunctionRequest) (*pb.LoadCompiledFunctionResponse, error) {
	rs, err := s.resolveWorkerSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	key := strings.TrimSpace(req.GetPackageKey())
	if !workerPackageKeyPattern.MatchString(key) {
		return nil, status.Errorf(codes.InvalidArgument, "invalid package_key %q", req.GetPackageKey())
	}
	model := strings.TrimSpace(req.GetModel())
	if rs.agentHost == "" {
		return nil, status.Error(codes.FailedPrecondition, "session runs on an external executor without a supervising vxpu-agent")
	}

	agentConn, err := s.agentConn(rs.agentHost)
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
		SessionId:  rs.backendSessionID,
		Name:       req.GetName(),
		Model:      model,
		PackageKey: key,
	}
	resp, err := rs.client.LoadCompiledFunction(ctx, fwd)
	if err != nil {
		return nil, err
	}
	rs.touch(s)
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

// CallFunction forwards a function invocation to the session's backend worker,
// applying the Go-selected speculation depth and drafter when the function has
// an active speculative WhileLoopOp plan and updating acceptance tracking from
// returned raw counts.
func (s *Server) CallFunction(ctx context.Context, req *pb.CallFunctionRequest) (*pb.CallFunctionResponse, error) {
	sessionID := req.GetSessionId()
	if tp, ok := s.tpSessions.Get(sessionID); ok {
		return tp.CallFunction(ctx, req)
	}
	fwdReq := req
	var commitPagedFrees func()
	if s.pagedKV.getSession(sessionID) != nil {
		if len(req.GetPrefixOps()) > 0 {
			if _, err := s.RunOps(ctx, &pb.RunOpsRequest{SessionId: sessionID, Ops: req.GetPrefixOps()}); err != nil {
				return nil, err
			}
			fwdReq = proto.CloneOf(fwdReq)
			fwdReq.PrefixOps = nil
		}
		rs, err := s.resolveWorkerSession(ctx, sessionID)
		if err != nil {
			return nil, err
		}
		translated, ok, err := s.pagedKV.translateCall(ctx, sessionID, rs, req.GetHandle(), req.GetInputHandles(), nil)
		if err != nil {
			return nil, err
		}
		if ok {
			if fwdReq == req {
				fwdReq = proto.CloneOf(fwdReq)
			}
			fwdReq.InputHandles = translated
		} else if err := s.pagedKV.materializeHandles(ctx, sessionID, rs, req.GetInputHandles(), nil); err != nil {
			return nil, err
		}
		if commitPagedFrees, err = s.preparePagedKVUnary(ctx, sessionID, nil, req.GetFreeHandles(), func(extra []uint64) {
			if fwdReq == req {
				fwdReq = proto.CloneOf(fwdReq)
			}
			fwdReq.FreeHandles = append(fwdReq.FreeHandles, extra...)
		}); err != nil {
			return nil, err
		}
	}
	needDepth := req.SpeculationDepth == nil
	needDrafter := req.SpeculationDrafter == nil && (needDepth || req.GetSpeculationDepth() > 0)
	if needDepth || needDrafter {
		if depth, drafter, ok := s.speculativeLoops.choose(sessionID, req.GetHandle()); ok {
			if fwdReq == req {
				fwdReq = proto.CloneOf(req)
			}
			if needDepth {
				fwdReq.SpeculationDepth = proto.Uint32(depth)
			}
			if needDrafter && fwdReq.GetSpeculationDepth() > 0 {
				fwdReq.SpeculationDrafter = drafter.Enum()
			}
		}
	}
	resp, err := forwardSessionRPC(ctx, s, sessionID, fwdReq, func(r *pb.CallFunctionRequest, sid string) { r.SessionId = sid }, false, func(c pb.TensorWorkerClient, r *pb.CallFunctionRequest) (*pb.CallFunctionResponse, error) {
		return c.CallFunction(ctx, r)
	})
	if err != nil {
		return nil, err
	}
	if commitPagedFrees != nil {
		commitPagedFrees()
	}
	if stats := resp.GetSpeculation(); stats != nil {
		if decision, updated := s.speculativeLoops.observe(sessionID, req.GetHandle(), stats); updated {
			klog.FromContext(ctx).V(2).Info(
				"Updated speculative while_loop plan",
				"session_id", sessionID,
				"handle", req.GetHandle(),
				"depth", decision.Depth,
				"reason", decision.Reason,
			)
		}
	}
	return resp, nil
}

// FreeFunctions forwards function handle release directly to the session's backend worker.
func (s *Server) FreeFunctions(ctx context.Context, req *pb.FreeFunctionsRequest) (*pb.FreeFunctionsResponse, error) {
	if tp, ok := s.tpSessions.Get(req.GetSessionId()); ok {
		return tp.FreeFunctions(ctx, req)
	}
	resp, err := forwardSessionRPC(ctx, s, req.GetSessionId(), req, func(r *pb.FreeFunctionsRequest, sid string) { r.SessionId = sid }, true, func(c pb.TensorWorkerClient, r *pb.FreeFunctionsRequest) (*pb.FreeFunctionsResponse, error) {
		return c.FreeFunctions(ctx, r)
	})
	if err != nil {
		return nil, err
	}
	s.speculativeLoops.forgetFunctions(req.GetSessionId(), req.GetHandles())
	s.functionPlans.forgetFunctions(req.GetSessionId(), req.GetHandles())
	s.planFeedback.forgetFunctions(req.GetSessionId(), req.GetHandles())
	s.pagedKV.forgetFunctions(req.GetSessionId(), req.GetHandles())
	return resp, nil
}

// GetSessionStats forwards per-function execution statistics and handle
// occupancy queries to the session's backend TensorWorker.
func (s *Server) GetSessionStats(ctx context.Context, req *pb.GetSessionStatsRequest) (*pb.GetSessionStatsResponse, error) {
	sessionID := req.GetSessionId()
	if tp, ok := s.tpSessions.Get(sessionID); ok {
		return tp.GetSessionStats(ctx, req)
	}
	rs, err := s.resolveWorkerSession(ctx, sessionID)
	if err != nil {
		return nil, err
	}
	fwd := req
	if rs.isServingSession {
		fwd = &pb.GetSessionStatsRequest{SessionId: rs.backendSessionID}
	}
	resp, err := rs.client.GetSessionStats(ctx, fwd)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			rs.onNotFound(ctx, s, sessionID)
		}
		return nil, err
	}
	rs.touch(s)
	if rs.isServingSession {
		resp.SessionId = sessionID
	}
	s.observeSessionPlanHealth(sessionID, resp.GetFunctions())
	s.annotateFunctionPlanStats(sessionID, resp.GetFunctions())
	if tracer := s.functionTracer.Load(); tracer != nil {
		tracer.recordSessionStats(ctx, sessionID, resp, s.workerSessionNowTime())
	}
	return resp, nil
}

// ShardTensor forwards an XLA SPMD tensor sharding request directly to the
// session's backend worker.
func (s *Server) ShardTensor(ctx context.Context, req *pb.ShardTensorRequest) (*pb.ShardTensorResponse, error) {
	return forwardSessionRPC(ctx, s, req.GetSessionId(), req, func(r *pb.ShardTensorRequest, sid string) { r.SessionId = sid }, false, func(c pb.TensorWorkerClient, r *pb.ShardTensorRequest) (*pb.ShardTensorResponse, error) {
		return c.ShardTensor(ctx, r)
	})
}

func sendStreamErrorReply(
	stream grpc.BidiStreamingServer[pb.StreamRequest, pb.StreamResponse],
	frameIndex uint64,
	code codes.Code,
	message string,
) error {
	return stream.Send(&pb.StreamResponse{
		Frame: &pb.StreamResponse_ErrorReply{
			ErrorReply: &pb.StreamErrorReply{
				FrameIndex: frameIndex,
				Code:       int32(code),
				Message:    message,
			},
		},
	})
}

type openedTensorStream struct {
	sessionID     string
	rs            resolvedWorkerSession
	backendStream pb.TensorWorker_TensorStreamClient
	cancel        context.CancelFunc
}

func (s *Server) openBackendTensorStream(
	stream grpc.BidiStreamingServer[pb.StreamRequest, pb.StreamResponse],
) (*openedTensorStream, error) {
	ctx := stream.Context()
	firstReq, err := stream.Recv()
	if errors.Is(err, io.EOF) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	open := firstReq.GetOpenStream()
	if open == nil {
		return nil, sendStreamErrorReply(stream, 0, codes.InvalidArgument, "first TensorStream frame must be open_stream")
	}

	sessionID := open.GetSessionId()
	if tp, ok := s.tpSessions.Get(sessionID); ok {
		return nil, tp.serveTensorStream(stream)
	}
	rs, err := s.resolveWorkerSession(ctx, sessionID)
	if err != nil {
		st := status.Convert(err)
		return nil, sendStreamErrorReply(stream, 0, st.Code(), st.Message())
	}

	backendCtx, backendCancel := context.WithCancel(ctx)
	backendStream, err := rs.client.TensorStream(backendCtx)
	if err != nil {
		backendCancel()
		return nil, err
	}

	fwdOpen := firstReq
	if rs.isServingSession {
		fwdOpen = &pb.StreamRequest{
			Frame: &pb.StreamRequest_OpenStream{
				OpenStream: &pb.StreamOpen{SessionId: rs.backendSessionID},
			},
		}
	}
	if err := backendStream.Send(fwdOpen); err != nil && !errors.Is(err, io.EOF) {
		backendCancel()
		return nil, err
	}

	firstResp, err := backendStream.Recv()
	if errors.Is(err, io.EOF) {
		backendCancel()
		return nil, nil
	}
	if err != nil {
		backendCancel()
		if status.Code(err) == codes.NotFound {
			rs.onNotFound(ctx, s, sessionID)
		}
		return nil, err
	}
	if errReply := firstResp.GetErrorReply(); errReply != nil {
		backendCancel()
		if errReply.GetFrameIndex() == 0 && codes.Code(errReply.GetCode()) == codes.NotFound {
			rs.onNotFound(ctx, s, sessionID)
		}
		return nil, stream.Send(firstResp)
	}
	if opened := firstResp.GetStreamOpened(); opened != nil && rs.isServingSession {
		opened.SessionId = sessionID
	}
	rs.touch(s)
	if err := stream.Send(firstResp); err != nil {
		backendCancel()
		return nil, err
	}
	return &openedTensorStream{
		sessionID:     sessionID,
		rs:            rs,
		backendStream: backendStream,
		cancel:        backendCancel,
	}, nil
}

// TensorStream proxies a bidirectional imperative tensor stream between a
// client and the session's assigned backend TensorWorker. It resolves the
// session from the initial StreamOpen frame, enforces session ownership for the
// lifetime of the stream, and tears down both directions cleanly when either
// side closes or fails. For multi-rank tensor-parallel sessions registered in
// tpSessions, TensorStream fans frames out across all rank streams with
// per-rank handle remapping and synchronizes all ranks on barrier frames.
func (s *Server) TensorStream(stream grpc.BidiStreamingServer[pb.StreamRequest, pb.StreamResponse]) error {
	opened, err := s.openBackendTensorStream(stream)
	if err != nil || opened == nil {
		return err
	}
	defer opened.cancel()

	done := make(chan struct{})
	defer close(done)

	var internalSyncPending atomic.Bool
	internalSyncCh := make(chan struct{}, 1)
	drainBackendStream := func() error {
		internalSyncPending.Store(true)
		if err := opened.backendStream.Send(&pb.StreamRequest{
			Frame: &pb.StreamRequest_Sync{
				Sync: &pb.StreamSync{RequestId: routerInternalStreamSyncID, Wait: proto.Bool(false)},
			},
		}); err != nil {
			internalSyncPending.Store(false)
			return err
		}
		select {
		case <-internalSyncCh:
			return nil
		case <-done:
			internalSyncPending.Store(false)
			return status.Error(codes.Canceled, "tensor stream closed while draining for paged KV")
		case <-stream.Context().Done():
			internalSyncPending.Store(false)
			return stream.Context().Err()
		}
	}

	var forwarderExiting atomic.Bool
	sendErrCh := make(chan error, 1)
	go func() {
		for {
			req, recvErr := stream.Recv()
			select {
			case <-done:
				sendErrCh <- nil
				return
			default:
			}
			if errors.Is(recvErr, io.EOF) {
				forwarderExiting.Store(true)
				if closeErr := opened.backendStream.CloseSend(); closeErr != nil && !errors.Is(closeErr, io.EOF) {
					sendErrCh <- closeErr
					return
				}
				sendErrCh <- nil
				return
			}
			if recvErr != nil {
				forwarderExiting.Store(true)
				opened.cancel()
				sendErrCh <- recvErr
				return
			}
			if syncReq := req.GetSync(); syncReq != nil && syncReq.GetRequestId() == routerInternalStreamSyncID {
				forwarderExiting.Store(true)
				opened.cancel()
				sendErrCh <- status.Errorf(codes.InvalidArgument, "stream sync request_id %d is reserved by router", routerInternalStreamSyncID)
				return
			}
			opened.rs.touch(s)
			var err error
			if req, err = s.preparePagedKVStreamFrame(stream.Context(), opened.sessionID, opened.rs, req, drainBackendStream); err != nil {
				forwarderExiting.Store(true)
				opened.cancel()
				sendErrCh <- err
				return
			}
			if call := req.GetCallFunction(); call != nil {
				needDepth := call.SpeculationDepth == nil
				needDrafter := call.SpeculationDrafter == nil && (needDepth || call.GetSpeculationDepth() > 0)
				if needDepth || needDrafter {
					if depth, drafter, ok := s.speculativeLoops.choose(opened.sessionID, call.GetFunctionHandle()); ok {
						req = proto.CloneOf(req)
						fwdCall := req.GetCallFunction()
						if needDepth {
							fwdCall.SpeculationDepth = proto.Uint32(depth)
						}
						if needDrafter && fwdCall.GetSpeculationDepth() > 0 {
							fwdCall.SpeculationDrafter = drafter.Enum()
						}
					}
				}
			}
			if sendErr := opened.backendStream.Send(req); sendErr != nil {
				forwarderExiting.Store(true)
				if errors.Is(sendErr, io.EOF) {
					sendErrCh <- nil
					return
				}
				opened.cancel()
				sendErrCh <- sendErr
				return
			}
		}
	}()

	for {
		resp, recvErr := opened.backendStream.Recv()
		if errors.Is(recvErr, io.EOF) {
			if forwarderExiting.Load() {
				return <-sendErrCh
			}
			select {
			case sendErr := <-sendErrCh:
				return sendErr
			default:
				return nil
			}
		}
		if recvErr != nil {
			if forwarderExiting.Load() {
				if sendErr := <-sendErrCh; sendErr != nil {
					return sendErr
				}
			}
			return recvErr
		}
		if sr := resp.GetSyncReply(); sr != nil && sr.GetRequestId() == routerInternalStreamSyncID && internalSyncPending.CompareAndSwap(true, false) {
			opened.rs.touch(s)
			for _, upd := range sr.GetSpeculationUpdates() {
				s.speculativeLoops.observe(opened.sessionID, upd.GetFunctionHandle(), upd.GetStats())
			}
			select {
			case internalSyncCh <- struct{}{}:
			case <-done:
				return nil
			case <-stream.Context().Done():
				return stream.Context().Err()
			}
			continue
		}
		opened.rs.touch(s)
		for _, upd := range resp.GetGetTensorReply().GetSpeculationUpdates() {
			s.speculativeLoops.observe(opened.sessionID, upd.GetFunctionHandle(), upd.GetStats())
		}
		for _, upd := range resp.GetSyncReply().GetSpeculationUpdates() {
			s.speculativeLoops.observe(opened.sessionID, upd.GetFunctionHandle(), upd.GetStats())
		}
		if err := stream.Send(resp); err != nil {
			return err
		}
	}
}

// resolvedWeightBlob pairs one safetensors WeightBlob with the requested
// tensor names known to reside in that blob.
type resolvedWeightBlob struct {
	// blob is the content-addressed safetensors blob descriptor.
	blob *pb.WeightBlob

	// tensorNames lists the unique sorted subset of requested tensor names
	// mapped to blob when the artifact carries a shard-to-tensor index.
	tensorNames []string
}

// resolvedModelWeights holds the resolved safetensors blobs for an artifact
// and whether each blob carries an exact shard-to-tensor mapping.
type resolvedModelWeights struct {
	// blobs lists the deduplicated, deterministically sorted weight blobs.
	blobs []resolvedWeightBlob

	// hasTensorMap reports whether each entry in blobs carries the exact
	// subset of requested tensor names belonging to that blob.
	hasTensorMap bool
}

// resolvedWeightChunk is one bounded StageBlobs and LoadModelWeights batch.
type resolvedWeightChunk struct {
	// blobs lists the WeightBlob descriptors loaded in this chunk.
	blobs []*pb.WeightBlob

	// shas lists the unique sha256 blob names staged for this chunk.
	shas []string

	// tensorNames restricts loading for this chunk, or is empty for full loads.
	tensorNames []string
}

// LoadModelWeights resolves a modelstore artifact or Hugging Face model ID and
// loads its safetensors weights into a worker session. Bare repository IDs
// default to the "main" tag. When a non-local Hugging Face repository is absent
// from modelstore, LoadModelWeights imports it into modelstore before staging
// and loading the weight blobs in bounded shard chunks through vxpu-agent
// StageBlobs and TensorWorker LoadModelWeights.
func (s *Server) LoadModelWeights(ctx context.Context, req *pb.LoadModelWeightsRequest) (*pb.LoadModelWeightsResponse, error) {
	rs, err := s.resolveWorkerSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	artifact := req.GetArtifact()
	if strings.TrimSpace(artifact) == "" {
		return nil, status.Error(codes.InvalidArgument, "artifact is required")
	}
	if len(req.GetBlobs()) > 0 {
		return nil, status.Error(codes.InvalidArgument, "blobs must not be set on router requests; specify artifact")
	}
	if rs.agentHost == "" {
		return nil, status.Error(codes.FailedPrecondition, "session runs on an external executor without a supervising vxpu-agent")
	}
	if s.weightStore == nil {
		return nil, status.Error(codes.FailedPrecondition, "modelstore is not configured on router")
	}

	repo, tag, err := parseLoadModelWeightsRef(artifact)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	rs.touch(s)
	resolved, imported, err := s.resolveModelWeightBlobs(ctx, artifact, repo, tag, req.GetTensorNames(), func() {
		rs.touch(s)
	})
	if err != nil {
		return nil, err
	}
	if imported {
		rs, err = s.resolveWorkerSession(ctx, req.GetSessionId())
		if err != nil {
			return nil, err
		}
		if rs.agentHost == "" {
			return nil, status.Error(codes.FailedPrecondition, "session runs on an external executor without a supervising vxpu-agent")
		}
	}

	agentConn, err := s.agentConn(rs.agentHost)
	if err != nil {
		return nil, err
	}
	chunks := buildWeightLoadChunks(resolved, req.GetTensorNames(), s.effectiveWeightStageChunkSize())
	mergedWeights, err := s.loadModelWeightChunks(ctx, rs, artifact, pb.NewAgentClient(agentConn), chunks)
	if err != nil {
		return nil, err
	}

	klog.FromContext(ctx).Info(
		"Loaded modelstore weights into TensorWorker session",
		"session_id", req.GetSessionId(),
		"artifact", artifact,
		"blobs", len(resolved.blobs),
		"chunks", len(chunks),
		"tensors", len(mergedWeights),
	)
	return &pb.LoadModelWeightsResponse{Weights: mergedWeights}, nil
}

func (s *Server) loadModelWeightChunks(
	ctx context.Context,
	rs resolvedWorkerSession,
	artifact string,
	agentClient pb.AgentClient,
	chunks []resolvedWeightChunk,
) ([]*pb.NamedTensorMeta, error) {
	var (
		mergedWeights []*pb.NamedTensorMeta
		loadedHandles []uint64
	)
	seenTensors := make(map[string]struct{})
	for _, chunk := range chunks {
		if _, err := agentClient.StageBlobs(ctx, &pb.StageBlobsRequest{Names: chunk.shas}); err != nil {
			freeLoadedWeightHandlesBestEffort(ctx, rs, artifact, loadedHandles)
			return nil, status.Errorf(status.Code(err), "staging weights for %q: %s", artifact, status.Convert(err).Message())
		}
		rs.touch(s)

		chunkResp, err := rs.client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
			SessionId:   rs.backendSessionID,
			Artifact:    artifact,
			TensorNames: chunk.tensorNames,
			Blobs:       chunk.blobs,
		})
		if err != nil {
			freeLoadedWeightHandlesBestEffort(ctx, rs, artifact, loadedHandles)
			return nil, err
		}
		rs.touch(s)

		for _, w := range chunkResp.GetWeights() {
			if h := w.GetTensor().GetHandle(); h != 0 {
				loadedHandles = append(loadedHandles, h)
			}
		}
		for _, w := range chunkResp.GetWeights() {
			name := w.GetName()
			if _, dup := seenTensors[name]; dup {
				freeLoadedWeightHandlesBestEffort(ctx, rs, artifact, loadedHandles)
				return nil, status.Errorf(codes.InvalidArgument, "duplicate tensor %q across weight blobs", name)
			}
			seenTensors[name] = struct{}{}
			mergedWeights = append(mergedWeights, w)
		}
	}
	slices.SortFunc(mergedWeights, func(a, b *pb.NamedTensorMeta) int {
		return cmp.Compare(a.GetName(), b.GetName())
	})
	return mergedWeights, nil
}

func (s *Server) weightImportPollInterval() time.Duration {
	if s.weightImportPoll > 0 {
		return s.weightImportPoll
	}
	return defaultWeightImportPoll
}

func (s *Server) effectiveWeightStageChunkSize() int {
	if s.weightStageChunkSize > 0 {
		return s.weightStageChunkSize
	}
	return defaultWeightStageChunkSize
}

func buildWeightLoadChunks(resolved resolvedModelWeights, requestedTensorNames []string, chunkSize int) []resolvedWeightChunk {
	if len(resolved.blobs) == 0 {
		return nil
	}
	if len(requestedTensorNames) > 0 && !resolved.hasTensorMap {
		blobs := make([]*pb.WeightBlob, len(resolved.blobs))
		shas := make([]string, len(resolved.blobs))
		for i, rb := range resolved.blobs {
			blobs[i] = rb.blob
			shas[i] = rb.blob.GetSha256()
		}
		return []resolvedWeightChunk{{
			blobs:       blobs,
			shas:        shas,
			tensorNames: requestedTensorNames,
		}}
	}
	if chunkSize <= 0 {
		chunkSize = defaultWeightStageChunkSize
	}
	chunks := make([]resolvedWeightChunk, 0, (len(resolved.blobs)+chunkSize-1)/chunkSize)
	for start := 0; start < len(resolved.blobs); start += chunkSize {
		end := min(start+chunkSize, len(resolved.blobs))
		part := resolved.blobs[start:end]
		blobs := make([]*pb.WeightBlob, len(part))
		shas := make([]string, len(part))
		var tensorNames []string
		for i, rb := range part {
			blobs[i] = rb.blob
			shas[i] = rb.blob.GetSha256()
			if len(requestedTensorNames) > 0 {
				tensorNames = append(tensorNames, rb.tensorNames...)
			}
		}
		if len(tensorNames) > 1 {
			slices.Sort(tensorNames)
			tensorNames = slices.Compact(tensorNames)
		}
		chunks = append(chunks, resolvedWeightChunk{
			blobs:       blobs,
			shas:        shas,
			tensorNames: tensorNames,
		})
	}
	return chunks
}

func freeLoadedWeightHandlesBestEffort(ctx context.Context, rs resolvedWorkerSession, artifact string, handles []uint64) {
	if len(handles) == 0 {
		return
	}
	freeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), workerDiagnosticTimeout)
	defer cancel()
	if _, err := rs.client.FreeTensors(freeCtx, &pb.FreeTensorsRequest{
		SessionId: rs.backendSessionID,
		Handles:   handles,
	}); err != nil {
		klog.FromContext(ctx).Error(err, "freeing partially loaded weight handles after LoadModelWeights failure",
			"session_id", rs.backendSessionID,
			"artifact", artifact,
			"handles", len(handles),
		)
	}
}

// resolveOrImportWeightsManifest fetches the OCI manifest for repo and tag
// from modelstore. When the manifest is missing for a non-local, non-internal
// repository, it asks modelstore to import the repository from the Hub, waits
// until the import reaches Ready, and fetches the resulting manifest. It
// reports whether an import was triggered.
func (s *Server) resolveOrImportWeightsManifest(
	ctx context.Context,
	artifact, repo, tag string,
	onPoll func(),
) (string, *weightstore.Manifest, bool, error) {
	storeErr := func(format string, args ...any) error {
		if ctx.Err() != nil {
			return status.FromContextError(ctx.Err()).Err()
		}
		return status.Errorf(codes.Unavailable, format, args...)
	}

	storeRepo := weightstore.RepositoryName(repo)
	manifest, err := s.weightStore.GetManifest(ctx, storeRepo, tag)
	if err == nil {
		return storeRepo, manifest, false, nil
	}
	if !errors.Is(err, weightstore.ErrNotFound) {
		return "", nil, false, storeErr("fetching manifest for %q: %v", artifact, err)
	}
	if strings.HasPrefix(storeRepo, "local/") || weightstore.IsInternalRepository(storeRepo) {
		return "", nil, false, status.Errorf(codes.NotFound, "artifact %q not found in modelstore", artifact)
	}

	klog.FromContext(ctx).Info("Importing missing model into modelstore for LoadModelWeights",
		"artifact", artifact, "repo", repo, "revision", tag)
	storeName, err := s.weightStore.ImportRepo(ctx, repo, tag)
	if err != nil {
		return "", nil, false, storeErr("importing %q into modelstore: %v", artifact, err)
	}
	if storeName == "" {
		storeName = storeRepo
	}
	manifest, err = s.waitForWeightsImport(ctx, artifact, storeName, tag, onPoll)
	if err != nil {
		return "", nil, false, err
	}
	return storeName, manifest, true, nil
}

// waitForWeightsImport polls modelstore's status for storeName until tag's
// manifest is ready, the import fails, or ctx ends. When another revision
// replaces modelstore's single per-repository import status slot, it checks
// whether tag's manifest is already present instead of waiting on or failing
// with the other revision's status.
func (s *Server) waitForWeightsImport(
	ctx context.Context,
	artifact, storeName, tag string,
	onPoll func(),
) (*weightstore.Manifest, error) {
	storeErr := func(format string, args ...any) error {
		if ctx.Err() != nil {
			return status.FromContextError(ctx.Err()).Err()
		}
		return status.Errorf(codes.Unavailable, format, args...)
	}

	poll := s.weightImportPollInterval()
	for {
		if onPoll != nil {
			onPoll()
		}
		ms, err := s.weightStore.GetModelStatus(ctx, storeName)
		if err != nil {
			return nil, storeErr("waiting for modelstore import of %q: %v", artifact, err)
		}
		if ms.Revision != "" && ms.Revision != tag {
			manifest, err := s.weightStore.GetManifest(ctx, storeName, tag)
			if err == nil {
				return manifest, nil
			}
			if errors.Is(err, weightstore.ErrNotFound) {
				return nil, status.Errorf(codes.Unavailable, "modelstore import of %q was superseded by revision %q before its manifest became available", artifact, ms.Revision)
			}
			return nil, storeErr("fetching manifest for %q: %v", artifact, err)
		}
		switch ms.Phase {
		case "Ready":
			manifest, err := s.weightStore.GetManifest(ctx, storeName, tag)
			if errors.Is(err, weightstore.ErrNotFound) {
				return nil, status.Errorf(codes.NotFound, "artifact %q not found in modelstore after import", artifact)
			}
			if err != nil {
				return nil, storeErr("fetching manifest for %q after import: %v", artifact, err)
			}
			return manifest, nil
		case "Failed":
			msg := strings.TrimSpace(ms.Message)
			if msg == "" {
				msg = "unknown modelstore import error"
			}
			return nil, status.Errorf(codes.Unavailable, "modelstore import of %q failed: %s", artifact, msg)
		}
		select {
		case <-ctx.Done():
			return nil, status.FromContextError(ctx.Err()).Err()
		case <-time.After(poll):
		}
	}
}

// resolveModelWeightBlobs reads an artifact's OCI manifest from modelstore and
// returns the safetensors WeightBlob descriptors required for tensorNames along
// with any known per-blob tensor routing.
func (s *Server) resolveModelWeightBlobs(
	ctx context.Context,
	artifact, repo, tag string,
	tensorNames []string,
	onPoll func(),
) (resolvedModelWeights, bool, error) {
	storeRepo, manifest, imported, err := s.resolveOrImportWeightsManifest(ctx, artifact, repo, tag, onPoll)
	if err != nil {
		return resolvedModelWeights{}, false, err
	}

	byFilename := make(map[string]string)
	var indexDigest, vxpuManifestDigest string
	for _, layer := range manifest.Layers {
		title := layer.Annotations["org.opencontainers.image.title"]
		switch {
		case strings.HasSuffix(title, ".safetensors"):
			sha, ok := parseSHA256Digest(layer.Digest)
			if !ok {
				return resolvedModelWeights{}, imported, status.Errorf(codes.FailedPrecondition, "artifact %q layer %q has invalid digest %q", artifact, title, layer.Digest)
			}
			byFilename[title] = sha
		case title == "model.safetensors.index.json":
			indexDigest = layer.Digest
		case title == "manifest.json":
			vxpuManifestDigest = layer.Digest
		}
	}

	if len(byFilename) > 0 {
		resolved, err := s.selectSafetensorsLayers(ctx, artifact, storeRepo, byFilename, indexDigest, tensorNames)
		return resolved, imported, err
	}
	if vxpuManifestDigest != "" {
		resolved, err := s.selectVXPUManifestBlobs(ctx, artifact, storeRepo, vxpuManifestDigest, tensorNames)
		return resolved, imported, err
	}
	return resolvedModelWeights{}, imported, status.Errorf(codes.FailedPrecondition, "artifact %q contains no safetensors weight blobs", artifact)
}

func (s *Server) selectSafetensorsLayers(
	ctx context.Context,
	artifact, repo string,
	byFilename map[string]string,
	indexDigest string,
	tensorNames []string,
) (resolvedModelWeights, error) {
	selected := make(map[string]*resolvedWeightBlob, len(byFilename))
	hasTensorMap := false
	if indexDigest != "" {
		data, err := s.weightStore.FetchBlob(ctx, repo, indexDigest)
		if err != nil {
			return resolvedModelWeights{}, status.Errorf(codes.Unavailable, "fetching safetensors index for %q: %v", artifact, err)
		}
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(data, &idx); err != nil {
			return resolvedModelWeights{}, status.Errorf(codes.FailedPrecondition, "parsing safetensors index for %q: %v", artifact, err)
		}
		if len(idx.WeightMap) > 0 {
			addShard := func(shard string) (*resolvedWeightBlob, error) {
				if entry, already := selected[shard]; already {
					return entry, nil
				}
				sha, ok := byFilename[shard]
				if !ok {
					return nil, status.Errorf(codes.FailedPrecondition, "artifact %q index references missing shard %q", artifact, shard)
				}
				entry := &resolvedWeightBlob{blob: &pb.WeightBlob{Sha256: sha, Filename: shard}}
				selected[shard] = entry
				return entry, nil
			}
			if len(tensorNames) > 0 {
				hasTensorMap = true
				seenRequested := make(map[string]struct{}, len(tensorNames))
				for _, name := range tensorNames {
					if _, dup := seenRequested[name]; dup {
						continue
					}
					seenRequested[name] = struct{}{}
					shard, ok := idx.WeightMap[name]
					if !ok {
						return resolvedModelWeights{}, status.Errorf(codes.NotFound, "tensor %q not found in artifact %q", name, artifact)
					}
					entry, err := addShard(shard)
					if err != nil {
						return resolvedModelWeights{}, err
					}
					entry.tensorNames = append(entry.tensorNames, name)
				}
			} else {
				for _, shard := range idx.WeightMap {
					if _, err := addShard(shard); err != nil {
						return resolvedModelWeights{}, err
					}
				}
			}
		}
	}
	if len(selected) == 0 {
		for filename, sha := range byFilename {
			selected[filename] = &resolvedWeightBlob{blob: &pb.WeightBlob{Sha256: sha, Filename: filename}}
		}
	}
	items := make([]resolvedWeightBlob, 0, len(selected))
	for _, entry := range selected {
		items = append(items, *entry)
	}
	return resolvedModelWeights{
		blobs:        sortAndDedupeResolvedBlobs(items),
		hasTensorMap: hasTensorMap,
	}, nil
}

func (s *Server) selectVXPUManifestBlobs(
	ctx context.Context,
	artifact, repo, manifestDigest string,
	tensorNames []string,
) (resolvedModelWeights, error) {
	data, err := s.weightStore.FetchBlob(ctx, repo, manifestDigest)
	if err != nil {
		return resolvedModelWeights{}, status.Errorf(codes.Unavailable, "fetching manifest.json for %q: %v", artifact, err)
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
		return resolvedModelWeights{}, status.Errorf(codes.FailedPrecondition, "parsing manifest.json for %q: %v", artifact, err)
	}

	selected := make(map[string]*resolvedWeightBlob)
	addFile := func(sha, filename string) *resolvedWeightBlob {
		if entry, already := selected[sha]; already {
			return entry
		}
		if filename == "" {
			filename = sha
		}
		entry := &resolvedWeightBlob{blob: &pb.WeightBlob{Sha256: sha, Filename: filename}}
		selected[sha] = entry
		return entry
	}
	hasTensorMap := false
	if len(tensorNames) > 0 && len(wm.Tensors) > 0 {
		hasTensorMap = true
		seenRequested := make(map[string]struct{}, len(tensorNames))
		for _, name := range tensorNames {
			if _, dup := seenRequested[name]; dup {
				continue
			}
			seenRequested[name] = struct{}{}
			t, ok := wm.Tensors[name]
			if !ok {
				return resolvedModelWeights{}, status.Errorf(codes.NotFound, "tensor %q not found in artifact %q", name, artifact)
			}
			if !isValidSHA256Hex(t.FileSHA256) {
				return resolvedModelWeights{}, status.Errorf(codes.FailedPrecondition, "artifact %q tensor %q has invalid file_sha256 %q", artifact, name, t.FileSHA256)
			}
			entry := addFile(t.FileSHA256, wm.Files[t.FileSHA256].Name)
			entry.tensorNames = append(entry.tensorNames, name)
		}
	} else {
		for sha, info := range wm.Files {
			if !isValidSHA256Hex(sha) {
				return resolvedModelWeights{}, status.Errorf(codes.FailedPrecondition, "artifact %q manifest has invalid file sha256 %q", artifact, sha)
			}
			addFile(sha, info.Name)
		}
	}
	if len(selected) == 0 {
		return resolvedModelWeights{}, status.Errorf(codes.FailedPrecondition, "artifact %q contains no safetensors weight blobs", artifact)
	}
	items := make([]resolvedWeightBlob, 0, len(selected))
	for _, entry := range selected {
		items = append(items, *entry)
	}
	return resolvedModelWeights{
		blobs:        sortAndDedupeResolvedBlobs(items),
		hasTensorMap: hasTensorMap,
	}, nil
}

func sortAndDedupeResolvedBlobs(items []resolvedWeightBlob) []resolvedWeightBlob {
	slices.SortFunc(items, func(a, b resolvedWeightBlob) int {
		if c := cmp.Compare(a.blob.GetFilename(), b.blob.GetFilename()); c != 0 {
			return c
		}
		return cmp.Compare(a.blob.GetSha256(), b.blob.GetSha256())
	})
	bySHA := make(map[string]int, len(items))
	out := make([]resolvedWeightBlob, 0, len(items))
	for _, item := range items {
		sha := item.blob.GetSha256()
		if idx, exists := bySHA[sha]; exists {
			out[idx].tensorNames = append(out[idx].tensorNames, item.tensorNames...)
			continue
		}
		bySHA[sha] = len(out)
		out = append(out, item)
	}
	for i := range out {
		if len(out[i].tensorNames) > 1 {
			slices.Sort(out[i].tensorNames)
			out[i].tensorNames = slices.Compact(out[i].tensorNames)
		}
	}
	return out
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
	rs, err := s.resolveWorkerSession(ctx, req.GetSessionId())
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

	workerResp, err := rs.client.SaveModelWeights(ctx, &pb.SaveModelWeightsRequest{
		SessionId:           rs.backendSessionID,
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
	rs.touch(s)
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

// parseLoadModelWeightsRef parses a LoadModelWeights artifact reference.
// It accepts either an explicit "repository:tag" reference or a bare model
// repository ID, defaulting the tag to "main".
func parseLoadModelWeightsRef(ref string) (repo, tag string, err error) {
	if strings.IndexFunc(ref, unicode.IsSpace) >= 0 {
		return "", "", fmt.Errorf("invalid artifact reference %q: whitespace is not allowed", ref)
	}
	if strings.Contains(ref, ":") {
		repo, _, tag, err = parseOCIArtifactRef(ref)
		return repo, tag, err
	}
	storeRepo := weightstore.RepositoryName(ref)
	if !weightstore.ValidRepositoryName(storeRepo) {
		return "", "", fmt.Errorf("invalid modelstore repository name %q", ref)
	}
	return ref, "main", nil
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
