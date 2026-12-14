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
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync/atomic"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

const (
	// workerPodID is the pod name suffix used when placing a TensorWorker pod in Kubernetes.
	workerPodID = "worker"

	// workerProcessName is the process name registered on vxpu-agent for TensorWorker.
	workerProcessName = "worker"

	// workerMaxMsgSize matches vxpu.worker_server.MAX_MESSAGE_BYTES (1 GiB)
	// so large tensor transfers pass through without extra framing.
	workerMaxMsgSize = 1024 * 1024 * 1024

	// defaultWorkerCreateTimeout bounds CreateSession calls that carry no
	// deadline while waiting for a freshly started worker process to open its port.
	defaultWorkerCreateTimeout = 30 * time.Second

	// workerDiagnosticTimeout bounds the single GetProcess lookup made when
	// CreateSession fails on the worker RPC.
	workerDiagnosticTimeout = 5 * time.Second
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

// workerConn returns a pooled gRPC connection to the TensorWorker at endpoint.
func (s *Server) workerConn(endpoint string) (*grpc.ClientConn, error) {
	if endpoint == "" {
		return nil, status.Error(codes.InvalidArgument, "worker endpoint cannot be empty")
	}
	s.mu.RLock()
	conn, ok := s.conns[endpoint]
	s.mu.RUnlock()
	if ok {
		return conn, nil
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if conn, ok := s.conns[endpoint]; ok {
		return conn, nil
	}
	conn, err := s.dialWorker(endpoint)
	if err != nil {
		return nil, status.Errorf(codes.Internal, "connecting to worker at %s: %v", endpoint, err)
	}
	if s.conns == nil {
		s.conns = make(map[string]*grpc.ClientConn)
	}
	s.conns[endpoint] = conn
	return conn, nil
}

func (s *Server) dialWorker(endpoint string) (*grpc.ClientConn, error) {
	creds := s.agentCreds
	if creds == nil {
		creds = insecure.NewCredentials()
	}
	return grpc.NewClient(
		endpoint,
		grpc.WithTransportCredentials(creds),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(workerMaxMsgSize),
			grpc.MaxCallSendMsgSize(workerMaxMsgSize),
		),
	)
}

func withDefaultTimeout(ctx context.Context, timeout time.Duration) (context.Context, context.CancelFunc) {
	if _, hasDeadline := ctx.Deadline(); hasDeadline {
		return ctx, func() {}
	}
	return context.WithTimeout(ctx, timeout)
}

// recordWorkerEndpoint updates the active worker endpoint for agentHost.
// When the worker restarts on a new port, recordWorkerEndpoint closes and
// removes the previous endpoint's pooled connection and drops stale sessions
// bound to that endpoint.
func (s *Server) recordWorkerEndpoint(ctx context.Context, agentHost, endpoint string) {
	s.mu.Lock()
	if s.workerEndpoints == nil {
		s.workerEndpoints = make(map[string]string)
	}
	prev := s.workerEndpoints[agentHost]
	if prev == endpoint {
		s.mu.Unlock()
		return
	}
	s.workerEndpoints[agentHost] = endpoint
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
	var dropped []string
	s.workerSessions.DeleteFunc(func(sid string, sess *workerSession) bool {
		if sess.agentHost == agentHost && sess.endpoint == prev {
			dropped = append(dropped, sid)
			return true
		}
		return false
	})
	for _, sid := range dropped {
		s.deleteWorkerSessionCR(ctx, sid)
	}
}

// dropWorkerEndpoint closes and removes a dead worker endpoint's pooled
// connection and drops any sessions bound to it.
func (s *Server) dropWorkerEndpoint(ctx context.Context, agentHost, endpoint string) {
	s.mu.Lock()
	if s.workerEndpoints[agentHost] == endpoint {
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
	var dropped []string
	s.workerSessions.DeleteFunc(func(sid string, sess *workerSession) bool {
		if sess.agentHost == agentHost && sess.endpoint == endpoint {
			dropped = append(dropped, sid)
			return true
		}
		return false
	})
	for _, sid := range dropped {
		s.deleteWorkerSessionCR(ctx, sid)
	}
}

// startWorker asks the agent at host to start the TensorWorker process and
// returns its published endpoint.
func (s *Server) startWorker(ctx context.Context, host string) (string, error) {
	var (
		endpoint string
		err      error
	)
	if s.hasLocalAgent() {
		endpoint, err = s.startAgentProcess(ctx, host, workerProcessName)
	} else {
		callCtx, cancel := withDefaultTimeout(ctx, s.createWorkerTimeout())
		defer cancel()
		endpoint, err = s.startAgentProcess(callCtx, host, workerProcessName, grpc.WaitForReady(true))
	}
	if err != nil {
		return "", err
	}
	s.recordWorkerEndpoint(ctx, host, endpoint)
	return endpoint, nil
}

// diagnoseWorkerCreateError queries the agent's process table once after a
// failed CreateSession RPC to surface crash exit status and output when the
// worker process is no longer running.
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
	resp, err := pb.NewAgentClient(conn).GetProcess(diagCtx, &pb.GetProcessRequest{Id: workerProcessName})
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

// CreateSession places a TensorWorker session on a GPU agent, starts the
// worker process on that agent if needed, opens a session on the worker, and
// records the session-to-worker mapping.
func (s *Server) CreateSession(ctx context.Context, req *pb.CreateSessionRequest) (*pb.CreateSessionResponse, error) {
	log := klog.FromContext(ctx)
	placement := PlanPlacement(s.accelerator, 0)
	agentHost, err := s.getOrStartPod(ctx, workerPodID, &placement)
	if err != nil {
		if ctx.Err() != nil {
			return nil, status.FromContextError(ctx.Err()).Err()
		}
		return nil, status.Errorf(codes.Internal, "placing worker: %v", err)
	}
	if agentHost == "" {
		return nil, status.Error(codes.Unavailable, "worker pod has no IP assigned yet")
	}

	endpoint, err := s.startWorker(ctx, agentHost)
	if err != nil {
		return nil, err
	}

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

	var podName string
	if !s.hasLocalAgent() && s.clientset != nil {
		podName = "vxpu-executor-" + workerPodID
	}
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

	sess.cachedGen = s.workerSessionGen.Add(1)
	s.workerSessions.Put(sessionID, sess)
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

// LoadModelWeights resolves a modelstore repository or artifact into its
// safetensors weight blobs, stages the needed blobs on the session's agent via
// StageBlobs, and asks the backend worker to load them into read-only session
// handles.
func (s *Server) LoadModelWeights(ctx context.Context, req *pb.LoadModelWeightsRequest) (*pb.LoadModelWeightsResponse, error) {
	client, sess, err := s.workerClientForSession(ctx, req.GetSessionId())
	if err != nil {
		return nil, err
	}
	if len(req.GetShards()) > 0 {
		return nil, status.Error(codes.InvalidArgument, "shards must not be set when calling vxpu-router")
	}
	for _, name := range req.GetNames() {
		if name == "" {
			return nil, status.Error(codes.InvalidArgument, "weight tensor name must not be empty")
		}
	}
	repo, tag, err := parseWeightArtifactRef(req.GetArtifact(), req.GetRevision())
	if err != nil {
		return nil, status.Errorf(codes.InvalidArgument, "%v", err)
	}
	if s.weightStore == nil {
		return nil, status.Error(codes.FailedPrecondition, "loading model weights requires modelstore (start router with --modelstore)")
	}

	shards, err := resolveModelWeightShards(ctx, s.weightStore, repo, tag, req.GetNames())
	if err != nil {
		return nil, err
	}
	shas := make([]string, 0, len(shards))
	seen := make(map[string]struct{}, len(shards))
	for _, shard := range shards {
		if _, dup := seen[shard.GetSha256()]; !dup {
			seen[shard.GetSha256()] = struct{}{}
			shas = append(shas, shard.GetSha256())
		}
	}

	aConn, err := s.agentConn(sess.agentHost)
	if err != nil {
		return nil, status.Errorf(codes.Internal, "connecting to agent %s: %v", sess.agentHost, err)
	}
	if _, err := pb.NewAgentClient(aConn).StageBlobs(ctx, &pb.StageBlobsRequest{Names: shas}); err != nil {
		return nil, err
	}

	workerReq := &pb.LoadModelWeightsRequest{
		SessionId: req.GetSessionId(),
		Artifact:  repo + ":" + tag,
		Names:     req.GetNames(),
		Shards:    shards,
	}
	resp, err := client.LoadModelWeights(ctx, workerReq)
	if err != nil {
		return nil, err
	}
	sess.touch(s.workerSessionNowTime())
	return resp, nil
}

func parseWeightArtifactRef(artifact, revision string) (repo, tag string, err error) {
	if artifact == "" {
		return "", "", fmt.Errorf("artifact is required")
	}
	if strings.Contains(artifact, ":") {
		rawRepo, inlineTag, err := weightstore.ParseArtifactRef(artifact)
		if err != nil {
			return "", "", err
		}
		if revision != "" && revision != inlineTag {
			return "", "", fmt.Errorf("artifact %q already includes tag %q; do not also set revision %q", artifact, inlineTag, revision)
		}
		return weightstore.RepositoryName(rawRepo), inlineTag, nil
	}
	if strings.ContainsAny(artifact, " \t\n\r") {
		return "", "", fmt.Errorf("invalid artifact %q: whitespace is not allowed", artifact)
	}
	tag = revision
	if tag == "" {
		tag = "main"
	}
	if strings.ContainsAny(tag, ": \t\n\r") {
		return "", "", fmt.Errorf("invalid revision %q", tag)
	}
	return weightstore.RepositoryName(artifact), tag, nil
}

func parseBlobSHA256(digest string) (string, error) {
	sha, ok := strings.CutPrefix(digest, "sha256:")
	if !ok || !isLowerHexSHA256(sha) {
		return "", fmt.Errorf("unsupported blob digest %q", digest)
	}
	return sha, nil
}

func isLowerHexSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

func resolveModelWeightShards(ctx context.Context, store *weightstore.Client, repo, tag string, names []string) ([]*pb.WeightShard, error) {
	manifest, err := store.GetManifest(ctx, repo, tag)
	if err != nil {
		if errors.Is(err, weightstore.ErrNotFound) {
			return nil, status.Errorf(codes.NotFound, "artifact %s:%s not found in modelstore", repo, tag)
		}
		return nil, status.Errorf(codes.Unavailable, "reading manifest for %s:%s: %v", repo, tag, err)
	}

	safetensorsByTitle := make(map[string]string)
	var indexDigest, compiledManifestDigest string
	for _, layer := range manifest.Layers {
		title := layer.Annotations["org.opencontainers.image.title"]
		switch {
		case title == "model.safetensors.index.json":
			indexDigest = layer.Digest
		case title == "manifest.json":
			compiledManifestDigest = layer.Digest
		case strings.HasSuffix(title, ".safetensors"):
			sha, err := parseBlobSHA256(layer.Digest)
			if err != nil {
				return nil, status.Errorf(codes.FailedPrecondition, "artifact %s:%s layer %q: %v", repo, tag, title, err)
			}
			safetensorsByTitle[title] = sha
		}
	}

	if len(safetensorsByTitle) > 0 {
		return resolveSafetensorsLayerShards(ctx, store, repo, tag, safetensorsByTitle, indexDigest, names)
	}
	if compiledManifestDigest != "" {
		return resolveCompiledManifestShards(ctx, store, repo, tag, compiledManifestDigest, names)
	}
	return nil, status.Errorf(codes.FailedPrecondition, "artifact %s:%s contains no safetensors weight shards", repo, tag)
}

func resolveSafetensorsLayerShards(
	ctx context.Context,
	store *weightstore.Client,
	repo, tag string,
	safetensorsByTitle map[string]string,
	indexDigest string,
	names []string,
) ([]*pb.WeightShard, error) {
	var filenames []string
	if indexDigest != "" {
		raw, err := store.FetchBlob(ctx, repo, indexDigest)
		if err != nil {
			return nil, status.Errorf(codes.Unavailable, "reading model.safetensors.index.json for %s:%s: %v", repo, tag, err)
		}
		var index struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(raw, &index); err != nil {
			return nil, status.Errorf(codes.FailedPrecondition, "parsing model.safetensors.index.json for %s:%s: %v", repo, tag, err)
		}
		selected := make(map[string]struct{})
		if len(names) > 0 {
			for _, name := range names {
				fn, ok := index.WeightMap[name]
				if !ok {
					return nil, status.Errorf(codes.NotFound, "weight tensor %q not found in %s:%s", name, repo, tag)
				}
				selected[fn] = struct{}{}
			}
		} else {
			for _, fn := range index.WeightMap {
				selected[fn] = struct{}{}
			}
		}
		for fn := range selected {
			if _, ok := safetensorsByTitle[fn]; !ok {
				return nil, status.Errorf(codes.FailedPrecondition, "shard %q referenced by index is missing from %s:%s", fn, repo, tag)
			}
			filenames = append(filenames, fn)
		}
	} else {
		for fn := range safetensorsByTitle {
			filenames = append(filenames, fn)
		}
	}
	sort.Strings(filenames)
	if len(filenames) == 0 {
		return nil, status.Errorf(codes.FailedPrecondition, "artifact %s:%s contains no safetensors weight shards", repo, tag)
	}
	shards := make([]*pb.WeightShard, 0, len(filenames))
	for _, fn := range filenames {
		shards = append(shards, &pb.WeightShard{Sha256: safetensorsByTitle[fn], Filename: fn})
	}
	return shards, nil
}

func resolveCompiledManifestShards(
	ctx context.Context,
	store *weightstore.Client,
	repo, tag, manifestDigest string,
	names []string,
) ([]*pb.WeightShard, error) {
	raw, err := store.FetchBlob(ctx, repo, manifestDigest)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "reading manifest.json for %s:%s: %v", repo, tag, err)
	}
	var cm struct {
		Files map[string]struct {
			Name string `json:"name"`
		} `json:"files"`
		Tensors map[string]struct {
			FileSHA256 string `json:"file_sha256"`
		} `json:"tensors"`
	}
	if err := json.Unmarshal(raw, &cm); err != nil {
		return nil, status.Errorf(codes.FailedPrecondition, "parsing manifest.json for %s:%s: %v", repo, tag, err)
	}

	selected := make(map[string]string)
	if len(names) > 0 {
		for _, name := range names {
			t, ok := cm.Tensors[name]
			if !ok {
				return nil, status.Errorf(codes.NotFound, "weight tensor %q not found in %s:%s", name, repo, tag)
			}
			if !isLowerHexSHA256(t.FileSHA256) {
				return nil, status.Errorf(codes.FailedPrecondition, "invalid shard sha256 %q for tensor %q in %s:%s", t.FileSHA256, name, repo, tag)
			}
			selected[t.FileSHA256] = cm.Files[t.FileSHA256].Name
		}
	} else if len(cm.Tensors) > 0 {
		for name, t := range cm.Tensors {
			if !isLowerHexSHA256(t.FileSHA256) {
				return nil, status.Errorf(codes.FailedPrecondition, "invalid shard sha256 %q for tensor %q in %s:%s", t.FileSHA256, name, repo, tag)
			}
			selected[t.FileSHA256] = cm.Files[t.FileSHA256].Name
		}
	} else {
		for sha, f := range cm.Files {
			if strings.HasSuffix(f.Name, ".safetensors") && isLowerHexSHA256(sha) {
				selected[sha] = f.Name
			}
		}
	}

	shards := make([]*pb.WeightShard, 0, len(selected))
	for sha, fn := range selected {
		shards = append(shards, &pb.WeightShard{Sha256: sha, Filename: fn})
	}
	sort.Slice(shards, func(i, j int) bool {
		if shards[i].GetFilename() != shards[j].GetFilename() {
			return shards[i].GetFilename() < shards[j].GetFilename()
		}
		return shards[i].GetSha256() < shards[j].GetSha256()
	})
	if len(shards) == 0 {
		return nil, status.Errorf(codes.FailedPrecondition, "artifact %s:%s contains no safetensors weight shards", repo, tag)
	}
	return shards, nil
}
