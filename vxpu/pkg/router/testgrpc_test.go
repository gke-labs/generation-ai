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
	"net/netip"
	"strings"
	"sync"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/health"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/status"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// startStoppableTestGRPC binds an ephemeral localhost TCP port, registers
// services on a new gRPC server, starts serving, and returns its address and an
// idempotent stop function. The stop function also runs during test cleanup.
func startStoppableTestGRPC(t *testing.T, register func(*grpc.Server), opts ...grpc.ServerOption) (string, func()) {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen: %v", err)
	}
	srv := grpc.NewServer(opts...)
	register(srv)
	go func() { _ = srv.Serve(lis) }()
	var once sync.Once
	stop := func() {
		once.Do(func() {
			srv.Stop()
			_ = lis.Close()
		})
	}
	t.Cleanup(stop)
	return lis.Addr().String(), stop
}

// startTestGRPC binds an ephemeral localhost TCP port, registers services on a
// new gRPC server, starts serving, and stops the server during test cleanup.
func startTestGRPC(t *testing.T, register func(*grpc.Server), opts ...grpc.ServerOption) string {
	t.Helper()
	addr, _ := startStoppableTestGRPC(t, register, opts...)
	return addr
}

// startExecutor serves a fake executor on a local port.
func startExecutor(t *testing.T, executor pb.ExecutorServer) string {
	t.Helper()
	return startTestGRPC(t, func(s *grpc.Server) {
		pb.RegisterExecutorServer(s, executor)
	})
}

// startAgent serves a fake agent on a local port.
func startAgent(t *testing.T, agent pb.AgentServer, opts ...grpc.ServerOption) string {
	t.Helper()
	return startTestGRPC(t, func(s *grpc.Server) {
		pb.RegisterAgentServer(s, agent)
	}, opts...)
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

// fakeAgentDialer starts agentSrv on a local port and returns a router
// agentDialer function that connects to it.
func fakeAgentDialer(t *testing.T, agentSrv pb.AgentServer) func(string) (*grpc.ClientConn, error) {
	t.Helper()
	addr := startAgent(t, agentSrv)
	return func(string) (*grpc.ClientConn, error) {
		return grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	}
}

// fakeAgent implements pb.AgentServer for router unit tests.
type fakeAgent struct {
	pb.UnimplementedAgentServer
	mu                  sync.Mutex
	endpoint            string
	compilerAddr        string
	softwareVersion     string
	processStatus       *pb.ProcessStatus
	postStartStatus     *pb.ProcessStatus
	startCalls          []*pb.StartProcessRequest
	stopCalls           []*pb.StopProcessRequest
	startErrors         []error
	stopErr             error
	getProcessErr       error
	getProcessCalls     int
	failGetProcessAfter int
	stagePkgCalls       []*pb.StagePackagesRequest
	stageBlobCalls      []*pb.StageBlobsRequest
	stagePkgErr         error
	stagePkgErrors      []error
	onStart             func(context.Context, *pb.StartProcessRequest) error
	onStage             func(*pb.StagePackagesRequest) error
	onStageBlobs        func(context.Context, *pb.StageBlobsRequest) error
}

func (f *fakeAgent) setEndpoint(ep string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.endpoint = ep
}

func (f *fakeAgent) setStatus(st *pb.ProcessStatus) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.processStatus = st
}

func (f *fakeAgent) DescribeMachine(_ context.Context, _ *pb.DescribeMachineRequest) (*pb.Probe, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return &pb.Probe{SoftwareVersion: f.softwareVersion}, nil
}

func (f *fakeAgent) StartProcess(ctx context.Context, req *pb.StartProcessRequest) (*pb.StartProcessResponse, error) {
	f.mu.Lock()
	f.startCalls = append(f.startCalls, req)
	var err error
	if len(f.startErrors) > 0 {
		err = f.startErrors[0]
		f.startErrors = f.startErrors[1:]
	}
	onStart := f.onStart
	f.mu.Unlock()
	if err != nil {
		return nil, err
	}
	if onStart != nil {
		if err := onStart(ctx, req); err != nil {
			return nil, err
		}
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if req.GetProcess() == "compiler" && f.compilerAddr != "" {
		return &pb.StartProcessResponse{
			Status: &pb.ProcessStatus{Id: req.GetId(), Process: req.GetProcess(), State: "running", Endpoint: f.compilerAddr},
		}, nil
	}
	ep := f.endpoint
	if ep == "" {
		ep = "127.0.0.1:50051"
	}
	pst := &pb.ProcessStatus{
		Id:       req.GetId(),
		Process:  req.GetProcess(),
		State:    "running",
		Pid:      1234,
		Endpoint: ep,
	}
	if f.postStartStatus != nil {
		f.processStatus = f.postStartStatus
	} else {
		f.processStatus = pst
	}
	return &pb.StartProcessResponse{Status: pst}, nil
}

func (f *fakeAgent) StopProcess(_ context.Context, req *pb.StopProcessRequest) (*pb.StopProcessResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.stopCalls = append(f.stopCalls, req)
	if f.stopErr != nil {
		return nil, f.stopErr
	}
	if !strings.HasPrefix(req.GetId(), "compiler") {
		f.processStatus = nil
	}
	return &pb.StopProcessResponse{}, nil
}

func (f *fakeAgent) GetProcess(_ context.Context, req *pb.GetProcessRequest) (*pb.GetProcessResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.getProcessCalls++
	if f.getProcessErr != nil && (f.failGetProcessAfter == 0 || f.getProcessCalls > f.failGetProcessAfter) {
		return nil, f.getProcessErr
	}
	if strings.HasPrefix(req.GetId(), "compiler") && f.compilerAddr != "" {
		return &pb.GetProcessResponse{
			Status: &pb.ProcessStatus{Id: req.GetId(), State: "running", Endpoint: f.compilerAddr},
		}, nil
	}
	if f.processStatus == nil {
		return nil, status.Errorf(codes.NotFound, "process %q not found", req.GetId())
	}
	return &pb.GetProcessResponse{Status: f.processStatus}, nil
}

func (f *fakeAgent) StagePackages(_ context.Context, req *pb.StagePackagesRequest) (*pb.StagePackagesResponse, error) {
	f.mu.Lock()
	f.stagePkgCalls = append(f.stagePkgCalls, req)
	var err error
	if len(f.stagePkgErrors) > 0 {
		err = f.stagePkgErrors[0]
		f.stagePkgErrors = f.stagePkgErrors[1:]
	} else if f.stagePkgErr != nil {
		err = f.stagePkgErr
	}
	onStage := f.onStage
	f.mu.Unlock()
	if err != nil {
		return nil, err
	}
	if onStage != nil {
		if err := onStage(req); err != nil {
			return nil, err
		}
	}
	return &pb.StagePackagesResponse{}, nil
}

func (f *fakeAgent) StageBlobs(ctx context.Context, req *pb.StageBlobsRequest) (*pb.StageBlobsResponse, error) {
	f.mu.Lock()
	f.stageBlobCalls = append(f.stageBlobCalls, req)
	onStageBlobs := f.onStageBlobs
	f.mu.Unlock()
	if onStageBlobs != nil {
		if err := onStageBlobs(ctx, req); err != nil {
			return nil, err
		}
	}
	return &pb.StageBlobsResponse{}, nil
}

const (
	defaultFakeCPUProbe = `{"cpu": "fake-cpu", "cpu_threads": 4, "ram_bytes": 1000000000}`
	defaultFakeGPUProbe = `{"device":"cuda","cpu":"AMD EPYC 9B45 48-Core Processor",` +
		`"cpu_threads":96,"simd":"avx512","gpu":"NVIDIA RTX PRO 6000","gpu_memory_bytes":102005473280,"gpu_count":2}`
	testTelemetry = `{"format":"vxpu-telemetry/1","by_kind_ms_per_step":{"dense":20,"experts":18},` +
		`"host_ops":{"decode":{"moe_experts":{"impl_ms":15}}},"experts":{"decode":{"0":{"1":5,"2":1},"1":{"3":6}}}}`
)

// fakeExecutor implements pb.ExecutorServer for router unit tests.
type fakeExecutor struct {
	pb.UnimplementedExecutorServer
	mu sync.Mutex

	loads                  int
	sessions               int
	refused                int
	describes              int
	state                  pb.LoadState
	unloaded               bool
	loadFailed             bool
	readyBetween           bool
	requireCatalogArtifact bool

	lastManifest string
	lastPlan     map[string]string
	lastPlanFile *planpb.PlanFile
	lastPrefill  []byte
	lastModel    string
	served       []string
	servedFrom   string

	probe         string
	emptyProbe    bool
	describeErr   error
	loadErr       error
	getLoadErr    error
	newSessionErr error
	execErr       error
	tokens        [][]int32
	sessionID     string

	loadStarted   chan struct{}
	loadGate      chan struct{}
	onLoad        func(*pb.LoadModelRequest) error
	onNewSession  func(*pb.NewSessionRequest) *pb.NewSessionResponse
	onExecute     func()
	executeStream func(*pb.ExecuteRequest, grpc.ServerStreamingServer[pb.ExecuteResponse]) error
	onServeRange  func(*pb.ServeRangeRequest) (*pb.ServeRangeResponse, error)
}

func (e *fakeExecutor) lastLoadedPrefill() string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return string(e.lastPrefill)
}

func (e *fakeExecutor) Describe(context.Context, *pb.DescribeRequest) (*pb.DescribeResponse, error) {
	e.mu.Lock()
	e.describes++
	err := e.describeErr
	empty := e.emptyProbe
	probe := e.probe
	e.mu.Unlock()
	if err != nil {
		return nil, err
	}
	if empty {
		return &pb.DescribeResponse{}, nil
	}
	if probe == "" {
		probe = defaultFakeCPUProbe
	}
	return &pb.DescribeResponse{HardwareJson: probe}, nil
}

func (e *fakeExecutor) DescribeNodes(context.Context, *pb.DescribeNodesRequest) (*pb.DescribeNodesResponse, error) {
	return &pb.DescribeNodesResponse{NodesJson: `[{"name":"submod_0","kind":"dense"},` +
		`{"name":"submod_1","kind":"experts","collection":"experts","index":0,"resident_bytes":4000000000},` +
		`{"name":"submod_2","kind":"dense"},` +
		`{"name":"submod_3","kind":"experts","collection":"experts","index":1,"resident_bytes":4000000000}]`}, nil
}

func (e *fakeExecutor) ServeNodes(_ context.Context, req *pb.ServeNodesRequest) (*pb.ServeNodesResponse, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.served, e.servedFrom = req.Nodes, req.ManifestJson
	return &pb.ServeNodesResponse{Port: 7000}, nil
}

func (e *fakeExecutor) ServeRange(ctx context.Context, req *pb.ServeRangeRequest) (*pb.ServeRangeResponse, error) {
	e.mu.Lock()
	fn := e.onServeRange
	e.mu.Unlock()
	if fn != nil {
		return fn(req)
	}
	return e.UnimplementedExecutorServer.ServeRange(ctx, req)
}

func (e *fakeExecutor) LoadModel(_ context.Context, req *pb.LoadModelRequest) (*pb.LoadModelResponse, error) {
	e.mu.Lock()
	started := e.loadStarted
	gate := e.loadGate
	requireArtifact := e.requireCatalogArtifact
	onLoad := e.onLoad
	e.mu.Unlock()
	if started != nil {
		select {
		case <-started:
		default:
			close(started)
		}
	}
	if gate != nil {
		<-gate
	}
	if _, bad := req.Plan["VXPU_REFUSED"]; bad {
		e.mu.Lock()
		e.refused++
		e.mu.Unlock()
		return nil, status.Error(codes.InvalidArgument, "plan refused: VXPU_REFUSED")
	}
	if requireArtifact && (len(req.DecodeGraph) == 0 || !strings.Contains(req.ManifestJson, "/blobs/abc")) {
		return nil, status.Error(codes.InvalidArgument, "unexpected artifact")
	}
	e.mu.Lock()
	e.loads++
	e.unloaded = false
	e.loadFailed = false
	e.lastManifest = req.ManifestJson
	e.lastPlan = req.Plan
	e.lastPlanFile = req.PlanFile
	e.lastPrefill = append([]byte(nil), req.GetPrefillGraph()...)
	e.lastModel = modelFromManifest(req.ManifestJson)
	err := e.loadErr
	e.mu.Unlock()
	if onLoad != nil {
		if hookErr := onLoad(req); hookErr != nil {
			return nil, hookErr
		}
	}
	if err != nil {
		return nil, err
	}
	return &pb.LoadModelResponse{Success: true}, nil
}

func (e *fakeExecutor) GetLoad(context.Context, *pb.GetLoadRequest) (*pb.GetLoadResponse, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.getLoadErr != nil {
		return nil, e.getLoadErr
	}
	planHash := e.lastPlanFile.GetPlanHash()
	if e.readyBetween {
		return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_READY, PlanHash: planHash}, nil
	}
	if e.unloaded {
		return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_NONE}, nil
	}
	if e.loadFailed {
		return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_FAILED, Error: "simulated executor load error"}, nil
	}
	if e.state != pb.LoadState_LOAD_STATE_NONE {
		return &pb.GetLoadResponse{State: e.state, PlanHash: planHash}, nil
	}
	if e.loads == 0 {
		return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_NONE}, nil
	}
	return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_READY, PlanHash: planHash}, nil
}

func (e *fakeExecutor) NewSession(_ context.Context, req *pb.NewSessionRequest) (*pb.NewSessionResponse, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.readyBetween {
		e.readyBetween = false
		return nil, status.Error(codes.FailedPrecondition, "model still loading")
	}
	if e.newSessionErr != nil {
		return nil, e.newSessionErr
	}
	if e.unloaded {
		return nil, status.Error(codes.FailedPrecondition, "model not loaded")
	}
	if e.loadFailed {
		return nil, status.Error(codes.Internal, "model load failed")
	}
	if e.state == pb.LoadState_LOAD_STATE_LOADING {
		return nil, status.Error(codes.FailedPrecondition, "model still loading")
	}
	e.sessions++
	if e.onNewSession != nil {
		return e.onNewSession(req), nil
	}
	id := e.sessionID
	if id == "" {
		id = "s1"
	}
	return &pb.NewSessionResponse{SessionId: id, PlanHash: e.lastPlanFile.GetPlanHash()}, nil
}

func (e *fakeExecutor) Execute(req *pb.ExecuteRequest, stream grpc.ServerStreamingServer[pb.ExecuteResponse]) error {
	e.mu.Lock()
	if e.execErr != nil {
		err := e.execErr
		e.mu.Unlock()
		return err
	}
	execStream := e.executeStream
	onExec := e.onExecute
	toks := []int32{10, 20, 30}
	if len(e.tokens) > 0 {
		toks = e.tokens[0]
		e.tokens = e.tokens[1:]
	}
	e.mu.Unlock()
	if execStream != nil {
		return execStream(req, stream)
	}
	if onExec != nil {
		onExec()
	}
	if err := stream.Send(&pb.ExecuteResponse{
		Response: &pb.GenerateResponse{TokenIds: toks},
	}); err != nil {
		return err
	}
	return stream.Send(&pb.ExecuteResponse{
		Response: &pb.GenerateResponse{Done: true},
	})
}

func (e *fakeExecutor) ExecuteChat(_ context.Context, req *pb.ExecuteChatRequest) (*pb.ExecuteChatResponse, error) {
	resp := &pb.ExecuteChatResponse{
		Response: &pb.ChatResponse{Text: "yes", SessionTokens: 12, NewPromptTokens: 2, Generated: 10, PrefillMs: 5, MsPerToken: 40},
	}
	if req.GetTelemetry() != pb.Telemetry_TELEMETRY_NONE {
		resp.TelemetryJson = testTelemetry
	}
	return resp, nil
}

func (e *fakeExecutor) TokenizeChat(context.Context, *pb.TokenizeChatRequest) (*pb.TokenizeChatResponse, error) {
	return &pb.TokenizeChatResponse{InputIds: []int32{1, 2, 3}}, nil
}
