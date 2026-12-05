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

	// workerMaxMsgSize matches vxpu.worker_server.MAX_MESSAGE_BYTES (256 MiB)
	// so large tensor transfers pass through without extra framing.
	workerMaxMsgSize = 256 * 1024 * 1024

	// workerCreateTimeout bounds CreateSession calls that carry no deadline
	// while waiting for a freshly started worker process to open its port.
	workerCreateTimeout = 30 * time.Second
)

// workerSession records the backend worker target for an active TensorWorker session.
type workerSession struct {
	// endpoint is the host:port of the backend TensorWorker gRPC server.
	endpoint string

	// agentHost is the agent host or host:port supervising the worker process.
	agentHost string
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

// startWorker asks the agent at host to start the TensorWorker process and
// returns its published endpoint.
func (s *Server) startWorker(ctx context.Context, host string) (string, error) {
	if s.hasLocalAgent() {
		return s.startAgentProcess(ctx, host, workerProcessName)
	}
	callCtx, cancel := withDefaultTimeout(ctx, workerCreateTimeout)
	defer cancel()
	return s.startAgentProcess(callCtx, host, workerProcessName, grpc.WaitForReady(true))
}

// workerClientForSession resolves the pooled TensorWorkerClient for sessionID.
func (s *Server) workerClientForSession(sessionID string) (pb.TensorWorkerClient, workerSession, error) {
	if sessionID == "" {
		return nil, workerSession{}, status.Error(codes.InvalidArgument, "session_id is required")
	}
	sess, ok := s.workerSessions.Get(sessionID)
	if !ok {
		return nil, workerSession{}, status.Errorf(codes.NotFound, "session %q not found", sessionID)
	}
	conn, err := s.workerConn(sess.endpoint)
	if err != nil {
		return nil, workerSession{}, err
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

	callCtx, cancel := withDefaultTimeout(ctx, workerCreateTimeout)
	defer cancel()
	resp, err := pb.NewTensorWorkerClient(conn).CreateSession(callCtx, req, grpc.WaitForReady(true))
	if err != nil {
		return nil, err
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
	client, _, err := s.workerClientForSession(req.GetSessionId())
	if err != nil {
		return nil, err
	}
	return client.PutTensor(ctx, req)
}

// GetTensor forwards a tensor download directly to the session's backend worker.
func (s *Server) GetTensor(ctx context.Context, req *pb.GetTensorRequest) (*pb.GetTensorResponse, error) {
	client, _, err := s.workerClientForSession(req.GetSessionId())
	if err != nil {
		return nil, err
	}
	return client.GetTensor(ctx, req)
}

// RunOp forwards an operator invocation directly to the session's backend worker.
func (s *Server) RunOp(ctx context.Context, req *pb.RunOpRequest) (*pb.RunOpResponse, error) {
	client, _, err := s.workerClientForSession(req.GetSessionId())
	if err != nil {
		return nil, err
	}
	return client.RunOp(ctx, req)
}

// FreeTensors forwards tensor handle release directly to the session's backend worker.
func (s *Server) FreeTensors(ctx context.Context, req *pb.FreeTensorsRequest) (*pb.FreeTensorsResponse, error) {
	client, _, err := s.workerClientForSession(req.GetSessionId())
	if err != nil {
		return nil, err
	}
	return client.FreeTensors(ctx, req)
}
