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
	"net"
	"net/netip"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/grpc/health"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// startTestGRPC binds an ephemeral localhost TCP port, registers services on a
// new gRPC server, starts serving, and stops the server during test cleanup.
func startTestGRPC(t *testing.T, register func(*grpc.Server)) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen: %v", err)
	}
	srv := grpc.NewServer()
	register(srv)
	go func() { _ = srv.Serve(lis) }()
	t.Cleanup(func() {
		srv.Stop()
		_ = lis.Close()
	})
	return lis.Addr().String()
}

// startExecutor serves a fake executor on a local port.
func startExecutor(t *testing.T, executor pb.ExecutorServer) string {
	t.Helper()
	return startTestGRPC(t, func(s *grpc.Server) {
		pb.RegisterExecutorServer(s, executor)
	})
}

// startAgent serves a fake agent on a local port.
func startAgent(t *testing.T, agent pb.AgentServer) string {
	t.Helper()
	return startTestGRPC(t, func(s *grpc.Server) {
		pb.RegisterAgentServer(s, agent)
	})
}

// startCompiler serves a fake compiler and a serving gRPC health endpoint on a
// local port.
func startCompiler(t *testing.T, compiler pb.CompilerServer) string {
	t.Helper()
	return startTestGRPC(t, func(s *grpc.Server) {
		pb.RegisterCompilerServer(s, compiler)
		hs := health.NewServer()
		hs.SetServingStatus("", healthpb.HealthCheckResponse_SERVING)
		healthpb.RegisterHealthServer(s, hs)
	})
}

// testAddrPort parses the TCP port from a host:port address returned by
// startTestGRPC.
func testAddrPort(t *testing.T, addr string) int {
	t.Helper()
	ap, err := netip.ParseAddrPort(addr)
	if err != nil {
		t.Fatalf("parse address %q: %v", addr, err)
	}
	return int(ap.Port())
}
