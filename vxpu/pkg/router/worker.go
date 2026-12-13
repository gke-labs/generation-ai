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
	"strings"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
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

// workerSession records the backend worker target for an active TensorWorker session.
type workerSession struct {
	// endpoint is the host:port of the backend TensorWorker gRPC server.
	endpoint string

	// agentHost is the agent host or host:port supervising the worker process.
	agentHost string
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
	s.workerSessions.DeleteFunc(func(_ string, sess workerSession) bool {
		return sess.agentHost == agentHost && sess.endpoint == prev
	})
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
	s.workerSessions.DeleteFunc(func(_ string, sess workerSession) bool {
		return sess.agentHost == agentHost && sess.endpoint == endpoint
	})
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
func (s *Server) workerClientForSession(sessionID string) (pb.TensorWorkerClient, error) {
	if sessionID == "" {
		return nil, status.Error(codes.InvalidArgument, "session_id is required")
	}
	sess, ok := s.workerSessions.Get(sessionID)
	if !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", sessionID)
	}
	conn, err := s.workerConn(sess.endpoint)
	if err != nil {
		return nil, err
	}
	return pb.NewTensorWorkerClient(conn), nil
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
	resp, err := pb.NewTensorWorkerClient(conn).CreateSession(callCtx, req, grpc.WaitForReady(true))
	if err != nil {
		return nil, s.diagnoseWorkerCreateError(ctx, agentHost, endpoint, err)
	}
	sessionID := resp.GetSessionId()
	if sessionID == "" {
		return nil, status.Error(codes.Internal, "worker returned empty session_id")
	}

	s.workerSessions.Put(sessionID, workerSession{
		endpoint:  endpoint,
		agentHost: agentHost,
	})
	log.Info("Created TensorWorker session", "session_id", sessionID, "device", resp.GetDevice(), "endpoint", endpoint, "agent", agentHost)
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
		return &pb.CloseSessionResponse{FreedTensors: 0}, nil
	}
	conn, err := s.workerConn(sess.endpoint)
	if err != nil {
		return nil, err
	}
	resp, err := pb.NewTensorWorkerClient(conn).CloseSession(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.workerSessions.Delete(sessionID)
		}
		return nil, err
	}
	s.workerSessions.Delete(sessionID)
	klog.FromContext(ctx).Info("Closed TensorWorker session", "session_id", sessionID, "endpoint", sess.endpoint, "freed_tensors", resp.GetFreedTensors())
	return resp, nil
}

// PutTensor forwards a tensor upload directly to the session's backend worker.
func (s *Server) PutTensor(ctx context.Context, req *pb.PutTensorRequest) (*pb.PutTensorResponse, error) {
	client, err := s.workerClientForSession(req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.PutTensor(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.workerSessions.Delete(req.GetSessionId())
		}
		return nil, err
	}
	return resp, nil
}

// GetTensor forwards a tensor download directly to the session's backend worker.
func (s *Server) GetTensor(ctx context.Context, req *pb.GetTensorRequest) (*pb.GetTensorResponse, error) {
	client, err := s.workerClientForSession(req.GetSessionId())
	if err != nil {
		return nil, err
	}
	return client.GetTensor(ctx, req)
}

// RunOp forwards an operator invocation directly to the session's backend worker.
func (s *Server) RunOp(ctx context.Context, req *pb.RunOpRequest) (*pb.RunOpResponse, error) {
	client, err := s.workerClientForSession(req.GetSessionId())
	if err != nil {
		return nil, err
	}
	return client.RunOp(ctx, req)
}

// FreeTensors forwards tensor handle release directly to the session's backend worker.
func (s *Server) FreeTensors(ctx context.Context, req *pb.FreeTensorsRequest) (*pb.FreeTensorsResponse, error) {
	client, err := s.workerClientForSession(req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.FreeTensors(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.workerSessions.Delete(req.GetSessionId())
		}
		return nil, err
	}
	return resp, nil
}

// Sync forwards a device synchronization barrier directly to the session's
// backend worker.
func (s *Server) Sync(ctx context.Context, req *pb.SyncRequest) (*pb.SyncResponse, error) {
	client, err := s.workerClientForSession(req.GetSessionId())
	if err != nil {
		return nil, err
	}
	resp, err := client.Sync(ctx, req)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.workerSessions.Delete(req.GetSessionId())
		}
		return nil, err
	}
	return resp, nil
}
