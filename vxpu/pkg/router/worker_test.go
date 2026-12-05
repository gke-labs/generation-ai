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
	"encoding/binary"
	"fmt"
	"math"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/gke-labs/generation-ai/vxpu/pkg/agent"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/mtls"
	"github.com/gke-labs/generation-ai/vxpu/pkg/pki"
)

type fakeTensor struct {
	shape []int64
	dtype string
	data  []byte
}

type fakeWorkerSession struct {
	device     string
	nextHandle uint64
	tensors    map[uint64]fakeTensor
}

type fakeTensorWorker struct {
	pb.UnimplementedTensorWorkerServer

	mu         sync.Mutex
	nextSessID int
	sessions   map[string]*fakeWorkerSession
	calls      map[string]int
	nextErr    map[string]error
}

func newFakeTensorWorker() *fakeTensorWorker {
	return &fakeTensorWorker{
		sessions: make(map[string]*fakeWorkerSession),
		calls:    make(map[string]int),
		nextErr:  make(map[string]error),
	}
}

func (w *fakeTensorWorker) setNextError(method string, err error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.nextErr[method] = err
}

func (w *fakeTensorWorker) callCount(method string) int {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.calls[method]
}

func (w *fakeTensorWorker) recordCallLocked(method string) error {
	w.calls[method]++
	if err, ok := w.nextErr[method]; ok {
		delete(w.nextErr, method)
		return err
	}
	return nil
}

func (w *fakeTensorWorker) CreateSession(_ context.Context, req *pb.CreateSessionRequest) (*pb.CreateSessionResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("CreateSession"); err != nil {
		return nil, err
	}
	w.nextSessID++
	sid := fmt.Sprintf("sess-%d", w.nextSessID)
	dev := req.GetDevice()
	if dev == "" {
		dev = "cuda:0"
	}
	w.sessions[sid] = &fakeWorkerSession{
		device:  dev,
		tensors: make(map[uint64]fakeTensor),
	}
	return &pb.CreateSessionResponse{SessionId: sid, Device: dev}, nil
}

func (w *fakeTensorWorker) CloseSession(_ context.Context, req *pb.CloseSessionRequest) (*pb.CloseSessionResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("CloseSession"); err != nil {
		return nil, err
	}
	sess, ok := w.sessions[req.GetSessionId()]
	if !ok {
		return &pb.CloseSessionResponse{FreedTensors: 0}, nil
	}
	freed := uint64(len(sess.tensors))
	delete(w.sessions, req.GetSessionId())
	return &pb.CloseSessionResponse{FreedTensors: freed}, nil
}

func (w *fakeTensorWorker) PutTensor(_ context.Context, req *pb.PutTensorRequest) (*pb.PutTensorResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("PutTensor"); err != nil {
		return nil, err
	}
	sess, ok := w.sessions[req.GetSessionId()]
	if !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	sess.nextHandle++
	h := sess.nextHandle
	sess.tensors[h] = fakeTensor{
		shape: append([]int64(nil), req.GetShape()...),
		dtype: req.GetDtype(),
		data:  append([]byte(nil), req.GetData()...),
	}
	return &pb.PutTensorResponse{
		Tensor: &pb.TensorMeta{Handle: h, Shape: req.GetShape(), Dtype: req.GetDtype()},
	}, nil
}

func (w *fakeTensorWorker) GetTensor(_ context.Context, req *pb.GetTensorRequest) (*pb.GetTensorResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("GetTensor"); err != nil {
		return nil, err
	}
	sess, ok := w.sessions[req.GetSessionId()]
	if !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	tensor, ok := sess.tensors[req.GetHandle()]
	if !ok {
		return nil, status.Errorf(codes.NotFound, "tensor handle %d not found", req.GetHandle())
	}
	return &pb.GetTensorResponse{
		Tensor: &pb.TensorMeta{Handle: req.GetHandle(), Shape: tensor.shape, Dtype: tensor.dtype},
		Data:   append([]byte(nil), tensor.data...),
	}, nil
}

func (w *fakeTensorWorker) RunOp(_ context.Context, req *pb.RunOpRequest) (*pb.RunOpResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("RunOp"); err != nil {
		return nil, err
	}
	sess, ok := w.sessions[req.GetSessionId()]
	if !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	for _, h := range req.GetFreeHandles() {
		delete(sess.tensors, h)
	}
	if req.GetOp() != "aten.add.Tensor" || len(req.GetArgs()) != 2 {
		return nil, status.Errorf(codes.InvalidArgument, "unsupported fake op %q", req.GetOp())
	}
	a, okA := sess.tensors[req.GetArgs()[0].GetTensorHandle()]
	b, okB := sess.tensors[req.GetArgs()[1].GetTensorHandle()]
	if !okA || !okB {
		return nil, status.Error(codes.NotFound, "input tensor handle not found")
	}
	aVals := decodeFloat32Slice(a.data)
	bVals := decodeFloat32Slice(b.data)
	outVals := make([]float32, len(aVals))
	for i := range outVals {
		outVals[i] = aVals[i] + bVals[i]
	}
	sess.nextHandle++
	h := sess.nextHandle
	sess.tensors[h] = fakeTensor{
		shape: append([]int64(nil), a.shape...),
		dtype: a.dtype,
		data:  encodeFloat32Slice(outVals),
	}
	return &pb.RunOpResponse{
		Result: &pb.OpResult{
			Kind: &pb.OpResult_Tensor{
				Tensor: &pb.TensorMeta{Handle: h, Shape: a.shape, Dtype: a.dtype},
			},
		},
	}, nil
}

func (w *fakeTensorWorker) FreeTensors(_ context.Context, req *pb.FreeTensorsRequest) (*pb.FreeTensorsResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("FreeTensors"); err != nil {
		return nil, err
	}
	sess, ok := w.sessions[req.GetSessionId()]
	if !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	var freed uint64
	for _, h := range req.GetHandles() {
		if _, exists := sess.tensors[h]; exists {
			delete(sess.tensors, h)
			freed++
		}
	}
	return &pb.FreeTensorsResponse{FreedCount: freed}, nil
}

func encodeFloat32Slice(vals []float32) []byte {
	buf := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return buf
}

func decodeFloat32Slice(buf []byte) []float32 {
	out := make([]float32, len(buf)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:]))
	}
	return out
}

func startFakeWorkerServer(t *testing.T, worker pb.TensorWorkerServer) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := grpc.NewServer()
	pb.RegisterTensorWorkerServer(srv, worker)
	go func() { _ = srv.Serve(lis) }()
	t.Cleanup(func() {
		srv.Stop()
		_ = lis.Close()
	})
	return lis.Addr().String()
}

func startRouterGRPC(t *testing.T, routerSrv *Server) pb.TensorWorkerClient {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	grpcSrv := grpc.NewServer()
	pb.RegisterEngineServer(grpcSrv, routerSrv)
	pb.RegisterTensorWorkerServer(grpcSrv, routerSrv)
	go func() { _ = grpcSrv.Serve(lis) }()
	t.Cleanup(func() {
		grpcSrv.Stop()
		_ = lis.Close()
		_ = routerSrv.Close()
	})

	conn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	return pb.NewTensorWorkerClient(conn)
}

func TestTensorWorker_EndToEnd_FakeAgentAndWorker(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)

	agentSrv := &fakeAgent{endpoint: workerAddr}
	agentLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	agentGRPC := grpc.NewServer()
	pb.RegisterAgentServer(agentGRPC, agentSrv)
	go func() { _ = agentGRPC.Serve(agentLis) }()
	t.Cleanup(func() {
		agentGRPC.Stop()
		_ = agentLis.Close()
	})

	routerSrv := NewServer(nil, "", "", "")
	routerSrv.UseLocalAgent(agentLis.Addr().String())
	client := startRouterGRPC(t, routerSrv)

	// 1. CreateSession starts "worker" on the local agent and tracks the session.
	sessResp, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sessResp.GetSessionId()
	if sid == "" || sessResp.GetDevice() != "cuda:0" {
		t.Fatalf("unexpected CreateSession response: %+v", sessResp)
	}
	if len(agentSrv.startCalls) != 1 || agentSrv.startCalls[0].GetId() != "worker" || agentSrv.startCalls[0].GetProcess() != "worker" {
		t.Fatalf("unexpected StartProcess calls: %+v", agentSrv.startCalls)
	}

	routerSrv.mu.RLock()
	pooledConn := routerSrv.conns[workerAddr]
	routerSrv.mu.RUnlock()
	if pooledConn == nil {
		t.Fatalf("expected pooled connection for worker %s", workerAddr)
	}

	// 2. PutTensor -> RunOp -> GetTensor -> FreeTensors -> CloseSession.
	putA, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sid, Shape: []int64{3}, Dtype: "float32", Data: encodeFloat32Slice([]float32{1, 2, 3}),
	})
	if err != nil {
		t.Fatalf("PutTensor(A): %v", err)
	}
	putB, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sid, Shape: []int64{3}, Dtype: "float32", Data: encodeFloat32Slice([]float32{10, 20, 30}),
	})
	if err != nil {
		t.Fatalf("PutTensor(B): %v", err)
	}

	opResp, err := client.RunOp(ctx, &pb.RunOpRequest{
		SessionId: sid,
		Op:        "aten.add.Tensor",
		Args: []*pb.OpArg{
			{Kind: &pb.OpArg_TensorHandle{TensorHandle: putA.GetTensor().GetHandle()}},
			{Kind: &pb.OpArg_TensorHandle{TensorHandle: putB.GetTensor().GetHandle()}},
		},
	})
	if err != nil {
		t.Fatalf("RunOp: %v", err)
	}
	sumHandle := opResp.GetResult().GetTensor().GetHandle()

	gotSum, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: sumHandle})
	if err != nil {
		t.Fatalf("GetTensor: %v", err)
	}
	gotVals := decodeFloat32Slice(gotSum.GetData())
	wantVals := []float32{11, 22, 33}
	for i, want := range wantVals {
		if gotVals[i] != want {
			t.Fatalf("gotVals[%d] = %v, want %v", i, gotVals[i], want)
		}
	}

	freeResp, err := client.FreeTensors(ctx, &pb.FreeTensorsRequest{
		SessionId: sid,
		Handles:   []uint64{putA.GetTensor().GetHandle()},
	})
	if err != nil {
		t.Fatalf("FreeTensors: %v", err)
	}
	if freeResp.GetFreedCount() != 1 {
		t.Fatalf("FreeTensors freed_count = %d, want 1", freeResp.GetFreedCount())
	}

	// Verify callee errors pass through directly with one attempt (no retries).
	for _, tc := range []struct {
		method string
		call   func() error
	}{
		{"PutTensor", func() error {
			_, err := client.PutTensor(ctx, &pb.PutTensorRequest{SessionId: sid, Shape: []int64{1}, Dtype: "float32", Data: encodeFloat32Slice([]float32{1})})
			return err
		}},
		{"GetTensor", func() error {
			_, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: sumHandle})
			return err
		}},
		{"RunOp", func() error {
			_, err := client.RunOp(ctx, &pb.RunOpRequest{SessionId: sid, Op: "aten.add.Tensor"})
			return err
		}},
		{"FreeTensors", func() error {
			_, err := client.FreeTensors(ctx, &pb.FreeTensorsRequest{SessionId: sid, Handles: []uint64{99}})
			return err
		}},
		{"CloseSession", func() error {
			_, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid})
			return err
		}},
	} {
		before := worker.callCount(tc.method)
		worker.setNextError(tc.method, status.Error(codes.Unavailable, "transient worker error"))
		err := tc.call()
		if status.Code(err) != codes.Unavailable {
			t.Fatalf("%s error code = %v, want Unavailable (err=%v)", tc.method, status.Code(err), err)
		}
		if got := worker.callCount(tc.method) - before; got != 1 {
			t.Fatalf("%s made %d worker attempts, want 1 (no retries)", tc.method, got)
		}
	}

	// Because CloseSession returned Unavailable above, session tracking remains so CloseSession can succeed next.
	closeResp, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid})
	if err != nil {
		t.Fatalf("CloseSession: %v", err)
	}
	if closeResp.GetFreedTensors() != 2 {
		t.Fatalf("CloseSession freed_tensors = %d, want 2", closeResp.GetFreedTensors())
	}
	if _, stillTracked := routerSrv.workerSessions.Get(sid); stillTracked {
		t.Fatalf("session %q still tracked after CloseSession", sid)
	}

	// 3. Idempotent CloseSession and unknown-session / empty-session errors.
	closeBefore := worker.callCount("CloseSession")
	closeAgain, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid})
	if err != nil || closeAgain.GetFreedTensors() != 0 {
		t.Fatalf("second CloseSession = (%+v, %v), want (freed=0, nil)", closeAgain, err)
	}
	if worker.callCount("CloseSession") != closeBefore {
		t.Fatalf("second CloseSession unexpectedly contacted backend worker")
	}

	for _, badSID := range []string{sid, "never-existed"} {
		if _, err := client.PutTensor(ctx, &pb.PutTensorRequest{SessionId: badSID}); status.Code(err) != codes.NotFound {
			t.Errorf("PutTensor(%q) code = %v, want NotFound", badSID, status.Code(err))
		}
		if _, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: badSID}); status.Code(err) != codes.NotFound {
			t.Errorf("GetTensor(%q) code = %v, want NotFound", badSID, status.Code(err))
		}
		if _, err := client.RunOp(ctx, &pb.RunOpRequest{SessionId: badSID}); status.Code(err) != codes.NotFound {
			t.Errorf("RunOp(%q) code = %v, want NotFound", badSID, status.Code(err))
		}
		if _, err := client.FreeTensors(ctx, &pb.FreeTensorsRequest{SessionId: badSID}); status.Code(err) != codes.NotFound {
			t.Errorf("FreeTensors(%q) code = %v, want NotFound", badSID, status.Code(err))
		}
	}

	if _, err := client.PutTensor(ctx, &pb.PutTensorRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("PutTensor(empty) code = %v, want InvalidArgument", status.Code(err))
	}
	if _, err := client.GetTensor(ctx, &pb.GetTensorRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("GetTensor(empty) code = %v, want InvalidArgument", status.Code(err))
	}
	if _, err := client.RunOp(ctx, &pb.RunOpRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("RunOp(empty) code = %v, want InvalidArgument", status.Code(err))
	}
	if _, err := client.FreeTensors(ctx, &pb.FreeTensorsRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("FreeTensors(empty) code = %v, want InvalidArgument", status.Code(err))
	}
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("CloseSession(empty) code = %v, want InvalidArgument", status.Code(err))
	}

	// 4. A second session reuses the same pooled worker connection.
	sess2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("second CreateSession: %v", err)
	}
	routerSrv.mu.RLock()
	pooledConnAfter := routerSrv.conns[workerAddr]
	routerSrv.mu.RUnlock()
	if pooledConnAfter != pooledConn {
		t.Fatal("expected second session on same worker endpoint to reuse pooled connection")
	}
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sess2.GetSessionId()}); err != nil {
		t.Fatalf("CloseSession(sess2): %v", err)
	}
}

func TestTensorWorker_K8sPodPlacement(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)

	clientset := fake.NewSimpleClientset()
	clientset.PrependReactor("create", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		pod := action.(k8stesting.CreateAction).GetObject().(*corev1.Pod)
		pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.244.2.50"}
		return false, nil, nil
	})

	agentSrv := &fakeAgent{endpoint: workerAddr}
	routerSrv := NewServer(clientset, "test-ns", "test-image", "nvidia-l4")
	routerSrv.agentDialer = fakeAgentDialer(t, agentSrv)
	client := startRouterGRPC(t, routerSrv)

	sessResp, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}

	pod, err := clientset.CoreV1().Pods("test-ns").Get(ctx, "vxpu-executor-worker", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("expected worker pod vxpu-executor-worker to be created: %v", err)
	}
	if got := pod.Spec.NodeSelector["cloud.google.com/gke-accelerator"]; got != "nvidia-l4" {
		t.Errorf("pod accelerator selector = %q, want nvidia-l4", got)
	}
	if got := pod.Spec.Containers[0].Resources.Limits[corev1.ResourceName("nvidia.com/gpu")]; got.String() != "1" {
		t.Errorf("pod GPU limit = %q, want 1", got.String())
	}

	putResp, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sessResp.GetSessionId(),
		Shape:     []int64{2},
		Dtype:     "float32",
		Data:      encodeFloat32Slice([]float32{3.5, -1.25}),
	})
	if err != nil {
		t.Fatalf("PutTensor: %v", err)
	}
	getResp, err := client.GetTensor(ctx, &pb.GetTensorRequest{
		SessionId: sessResp.GetSessionId(),
		Handle:    putResp.GetTensor().GetHandle(),
	})
	if err != nil {
		t.Fatalf("GetTensor: %v", err)
	}
	vals := decodeFloat32Slice(getResp.GetData())
	if len(vals) != 2 || vals[0] != 3.5 || vals[1] != -1.25 {
		t.Fatalf("GetTensor vals = %v, want [3.5 -1.25]", vals)
	}
	closeResp, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sessResp.GetSessionId()})
	if err != nil || closeResp.GetFreedTensors() != 1 {
		t.Fatalf("CloseSession = (%+v, %v), want (freed=1, nil)", closeResp, err)
	}
}

type workerTestAgent struct {
	pb.UnimplementedAgentServer

	mu         sync.Mutex
	endpoint   string
	procStatus *pb.ProcessStatus
	startCalls int
	getCalls   int
}

func (a *workerTestAgent) setEndpoint(ep string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.endpoint = ep
}

func (a *workerTestAgent) setStatus(st *pb.ProcessStatus) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.procStatus = st
}

func (a *workerTestAgent) getProcessCalls() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.getCalls
}

func (a *workerTestAgent) StartProcess(_ context.Context, req *pb.StartProcessRequest) (*pb.StartProcessResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.startCalls++
	return &pb.StartProcessResponse{
		Status: &pb.ProcessStatus{
			Id:       req.GetId(),
			Process:  req.GetProcess(),
			State:    "running",
			Endpoint: a.endpoint,
		},
	}, nil
}

func (a *workerTestAgent) GetProcess(_ context.Context, req *pb.GetProcessRequest) (*pb.GetProcessResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.getCalls++
	if a.procStatus != nil {
		return &pb.GetProcessResponse{Status: a.procStatus}, nil
	}
	return &pb.GetProcessResponse{
		Status: &pb.ProcessStatus{
			Id:       req.GetId(),
			Process:  req.GetId(),
			State:    "running",
			Endpoint: a.endpoint,
		},
	}, nil
}

func startWorkerTestAgent(t *testing.T, srv *workerTestAgent) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	grpcSrv := grpc.NewServer()
	pb.RegisterAgentServer(grpcSrv, srv)
	go func() { _ = grpcSrv.Serve(lis) }()
	t.Cleanup(func() {
		grpcSrv.Stop()
		_ = lis.Close()
	})
	return lis.Addr().String()
}

func TestTensorWorker_K8sPodPlacement_ConcurrentCreateSession(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)

	clientset := fake.NewSimpleClientset()
	var (
		mu                    sync.Mutex
		alreadyExistsReturned int
	)

	// Never block inside a client-go fake reactor (Fake.Invokes holds Fake.Lock()).
	// Simulate a concurrent creator winning the Create race by adding the running
	// pod to the tracker on the first Create and returning AlreadyExists so
	// getOrStartPod exercises the AlreadyExists -> wait-for-IP path cleanly.
	clientset.PrependReactor("create", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		pod := action.(k8stesting.CreateAction).GetObject().(*corev1.Pod).DeepCopy()
		if pod.Namespace == "" {
			pod.Namespace = action.GetNamespace()
		}
		pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.244.2.55"}
		mu.Lock()
		first := alreadyExistsReturned == 0
		alreadyExistsReturned++
		mu.Unlock()
		if first {
			if err := clientset.Tracker().Add(pod); err != nil {
				return true, nil, err
			}
		}
		return true, nil, apierrors.NewAlreadyExists(corev1.Resource("pods"), pod.Name)
	})

	agentSrv := &workerTestAgent{endpoint: workerAddr}
	routerSrv := NewServer(clientset, "test-ns", "test-image", "nvidia-l4")
	routerSrv.agentDialer = fakeAgentDialer(t, agentSrv)
	client := startRouterGRPC(t, routerSrv)

	const numCallers = 4
	type result struct {
		resp *pb.CreateSessionResponse
		err  error
	}
	results := make(chan result, numCallers)
	for range numCallers {
		go func() {
			resp, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
			results <- result{resp: resp, err: err}
		}()
	}

	sids := make(map[string]bool)
	for range numCallers {
		r := <-results
		if r.err != nil {
			t.Fatalf("concurrent CreateSession failed: %v", r.err)
		}
		sids[r.resp.GetSessionId()] = true
	}
	if len(sids) != numCallers {
		t.Fatalf("expected %d distinct session IDs, got %v", numCallers, sids)
	}
	mu.Lock()
	gotAlreadyExists := alreadyExistsReturned
	mu.Unlock()
	if gotAlreadyExists < 1 {
		t.Fatalf("expected AlreadyExists path to be exercised at least once, got %d", gotAlreadyExists)
	}
}

func TestTensorWorker_WorkerRestartCleanup(t *testing.T) {
	ctx := t.Context()
	worker1 := newFakeTensorWorker()
	addr1 := startFakeWorkerServer(t, worker1)
	worker2 := newFakeTensorWorker()
	worker2.nextSessID = 100
	addr2 := startFakeWorkerServer(t, worker2)

	agentSrv := &workerTestAgent{endpoint: addr1}
	agentAddr := startWorkerTestAgent(t, agentSrv)

	routerSrv := NewServer(nil, "", "", "")
	routerSrv.UseLocalAgent(agentAddr)
	client := startRouterGRPC(t, routerSrv)

	sess1, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession(1): %v", err)
	}
	if _, ok := routerSrv.workerSessions.Get(sess1.GetSessionId()); !ok {
		t.Fatalf("expected session %q to be tracked", sess1.GetSessionId())
	}

	// Simulate worker restarting on a newly allocated port.
	agentSrv.setEndpoint(addr2)
	sess2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession(2): %v", err)
	}

	routerSrv.mu.RLock()
	_, hasOldConn := routerSrv.conns[addr1]
	_, hasNewConn := routerSrv.conns[addr2]
	routerSrv.mu.RUnlock()
	if hasOldConn {
		t.Errorf("stale connection for old endpoint %s was not removed from s.conns", addr1)
	}
	if !hasNewConn {
		t.Errorf("expected pooled connection for new endpoint %s", addr2)
	}
	if _, ok := routerSrv.workerSessions.Get(sess1.GetSessionId()); ok {
		t.Errorf("stale session %q from old endpoint %s was not pruned", sess1.GetSessionId(), addr1)
	}
	if _, ok := routerSrv.workerSessions.Get(sess2.GetSessionId()); !ok {
		t.Errorf("active session %q on new endpoint %s should remain tracked", sess2.GetSessionId(), addr2)
	}
	if _, err := client.PutTensor(ctx, &pb.PutTensorRequest{SessionId: sess1.GetSessionId()}); status.Code(err) != codes.NotFound {
		t.Errorf("PutTensor on pruned session code = %v, want NotFound", status.Code(err))
	}
}

func TestTensorWorker_CreateSessionCrashDiagnostics(t *testing.T) {
	ctx := t.Context()

	// Allocate and immediately close a TCP port so dialing it never succeeds.
	deadLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	deadAddr := deadLis.Addr().String()
	_ = deadLis.Close()

	agentSrv := &workerTestAgent{
		endpoint: deadAddr,
		procStatus: &pb.ProcessStatus{
			Id:       "worker",
			Process:  "worker",
			State:    "exited with code 1",
			ExitCode: 1,
			Output:   "RuntimeError: CUDA initialization failed",
		},
	}
	agentAddr := startWorkerTestAgent(t, agentSrv)

	routerSrv := NewServer(nil, "", "", "")
	routerSrv.workerCreateTimeout = 100 * time.Millisecond
	routerSrv.UseLocalAgent(agentAddr)
	client := startRouterGRPC(t, routerSrv)

	_, err = client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda"})
	if status.Code(err) != codes.Unavailable {
		t.Fatalf("CreateSession error code = %v, want Unavailable (err=%v)", status.Code(err), err)
	}
	if !strings.Contains(err.Error(), "exited with code 1") || !strings.Contains(err.Error(), "CUDA initialization failed") {
		t.Fatalf("CreateSession error = %q, want worker exit state and output", err.Error())
	}
	if got := agentSrv.getProcessCalls(); got != 1 {
		t.Fatalf("GetProcess calls = %d, want 1", got)
	}

	routerSrv.mu.RLock()
	_, hasDeadConn := routerSrv.conns[deadAddr]
	routerSrv.mu.RUnlock()
	if hasDeadConn {
		t.Errorf("dead worker connection %s should have been dropped from s.conns", deadAddr)
	}

	// When the worker is still running and rejects CreateSession (for example InvalidArgument),
	// preserve the worker's error verbatim.
	liveWorker := newFakeTensorWorker()
	liveAddr := startFakeWorkerServer(t, liveWorker)
	liveWorker.setNextError("CreateSession", status.Error(codes.InvalidArgument, "unsupported device"))
	agentSrv.setEndpoint(liveAddr)
	agentSrv.setStatus(&pb.ProcessStatus{Id: "worker", Process: "worker", State: "running", Endpoint: liveAddr})

	_, err = client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "tpu"})
	if status.Code(err) != codes.InvalidArgument || !strings.Contains(err.Error(), "unsupported device") {
		t.Fatalf("CreateSession running-worker error = %v, want InvalidArgument(unsupported device)", err)
	}
}

func TestTensorWorker_PruneExpiredSessionOnNotFound(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)

	agentSrv := &workerTestAgent{endpoint: workerAddr}
	agentAddr := startWorkerTestAgent(t, agentSrv)

	routerSrv := NewServer(nil, "", "", "")
	routerSrv.UseLocalAgent(agentAddr)
	client := startRouterGRPC(t, routerSrv)

	// 1. Live session: GetTensor/RunOp NotFound for a missing handle must NOT prune the session.
	liveSess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession(live): %v", err)
	}
	if _, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: liveSess.GetSessionId(), Handle: 999}); status.Code(err) != codes.NotFound {
		t.Fatalf("GetTensor(missing handle) code = %v, want NotFound", status.Code(err))
	}
	if _, ok := routerSrv.workerSessions.Get(liveSess.GetSessionId()); !ok {
		t.Fatalf("GetTensor NotFound for missing handle must not prune live session %q", liveSess.GetSessionId())
	}
	if _, err := client.RunOp(ctx, &pb.RunOpRequest{
		SessionId: liveSess.GetSessionId(),
		Op:        "aten.add.Tensor",
		Args: []*pb.OpArg{
			{Kind: &pb.OpArg_TensorHandle{TensorHandle: 998}},
			{Kind: &pb.OpArg_TensorHandle{TensorHandle: 999}},
		},
	}); status.Code(err) != codes.NotFound {
		t.Fatalf("RunOp(missing handle) code = %v, want NotFound", status.Code(err))
	}
	if _, ok := routerSrv.workerSessions.Get(liveSess.GetSessionId()); !ok {
		t.Fatalf("RunOp NotFound for missing handle must not prune live session %q", liveSess.GetSessionId())
	}

	// 2. Expired session on PutTensor NotFound is pruned from workerSessions.
	putSess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession(put): %v", err)
	}
	worker.mu.Lock()
	delete(worker.sessions, putSess.GetSessionId())
	worker.mu.Unlock()

	if _, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: putSess.GetSessionId(), Shape: []int64{1}, Dtype: "float32", Data: encodeFloat32Slice([]float32{1}),
	}); status.Code(err) != codes.NotFound {
		t.Fatalf("PutTensor(expired) code = %v, want NotFound", status.Code(err))
	}
	if _, ok := routerSrv.workerSessions.Get(putSess.GetSessionId()); ok {
		t.Errorf("PutTensor NotFound did not prune expired session %q", putSess.GetSessionId())
	}

	// 3. Expired session on FreeTensors NotFound is pruned from workerSessions.
	freeSess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession(free): %v", err)
	}
	worker.mu.Lock()
	delete(worker.sessions, freeSess.GetSessionId())
	worker.mu.Unlock()

	if _, err := client.FreeTensors(ctx, &pb.FreeTensorsRequest{
		SessionId: freeSess.GetSessionId(), Handles: []uint64{1},
	}); status.Code(err) != codes.NotFound {
		t.Fatalf("FreeTensors(expired) code = %v, want NotFound", status.Code(err))
	}
	if _, ok := routerSrv.workerSessions.Get(freeSess.GetSessionId()); ok {
		t.Errorf("FreeTensors NotFound did not prune expired session %q", freeSess.GetSessionId())
	}
}

func findRouterTestGitRoot() string {
	dir, err := os.Getwd()
	if err != nil {
		return ""
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, ".git")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

func findRouterTestPythonBin(root string) string {
	if root != "" {
		venvPy := filepath.Join(root, ".venv/bin/python")
		if _, err := os.Stat(venvPy); err == nil {
			return venvPy
		}
	}
	if py, err := exec.LookPath("python3"); err == nil {
		return py
	}
	return "python3"
}

func TestTensorWorker_LocalAgentRealPythonWorker(t *testing.T) {
	root := findRouterTestGitRoot()
	pyBin := findRouterTestPythonBin(root)

	checkCmd := exec.Command(pyBin, "-c", "import vxpu.worker_server")
	if root != "" {
		checkCmd.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
	}
	if out, err := checkCmd.CombinedOutput(); err != nil {
		t.Skipf("python vxpu.worker_server unavailable: %v (%s)", err, strings.TrimSpace(string(out)))
	}

	runCase := func(t *testing.T, useMTLS bool) {
		ctx := t.Context()

		var agentTLSDir string
		var agentOpts []grpc.ServerOption

		routerSrv := NewServer(nil, "", "", "")
		if useMTLS {
			pkiDir := t.TempDir()
			if err := pki.EnsureDir(ctx, pkiDir, pki.Options{}); err != nil {
				t.Fatalf("pki.EnsureDir: %v", err)
			}
			agentTLSDir = filepath.Join(pkiDir, "agent")
			agentCreds, err := mtls.LoadAgentServerCredentials(ctx, agentTLSDir)
			if err != nil {
				t.Fatalf("LoadAgentServerCredentials: %v", err)
			}
			agentOpts = append(agentOpts, grpc.Creds(agentCreds))

			coordCreds, err := mtls.LoadCoordinatorClientCredentials(ctx, filepath.Join(pkiDir, "coordinator"))
			if err != nil {
				t.Fatalf("LoadCoordinatorClientCredentials: %v", err)
			}
			routerSrv.UseAgentCredentials(coordCreds)
		}

		procs := agent.DefaultProcesses()
		cfg := procs["worker"]
		cfg.Binary = pyBin
		if root != "" {
			cfg.Env = append(cfg.Env, "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
			venvBin := filepath.Join(root, ".venv/bin")
			if _, err := os.Stat(venvBin); err == nil {
				cfg.Env = append(cfg.Env, "PATH="+venvBin+":"+os.Getenv("PATH"))
			}
		}
		procs["worker"] = cfg

		agentSrv := agent.NewServer("", t.TempDir(), nil)
		agentSrv.Host = "127.0.0.1"
		agentSrv.TLSDir = agentTLSDir
		agentSrv.Processes = procs

		agentLis, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		agentGRPC := grpc.NewServer(agentOpts...)
		pb.RegisterAgentServer(agentGRPC, agentSrv)
		go func() { _ = agentGRPC.Serve(agentLis) }()
		t.Cleanup(func() {
			stopCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
			defer cancel()
			_, _ = agentSrv.StopProcess(stopCtx, &pb.StopProcessRequest{Id: "worker"})
			agentGRPC.Stop()
			_ = agentLis.Close()
		})

		routerSrv.UseLocalAgent(agentLis.Addr().String())
		client := startRouterGRPC(t, routerSrv)

		reqDevice := os.Getenv("VXPU_TEST_DEVICE")
		sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: reqDevice})
		if err != nil {
			t.Fatalf("CreateSession: %v", err)
		}
		sid := sess.GetSessionId()
		if reqDevice == "cuda" && !strings.HasPrefix(sess.GetDevice(), "cuda:") {
			t.Fatalf("CreateSession device = %q, want cuda:*", sess.GetDevice())
		}

		putA, err := client.PutTensor(ctx, &pb.PutTensorRequest{
			SessionId: sid, Shape: []int64{2, 3}, Dtype: "float32", Data: encodeFloat32Slice([]float32{1, 2, 3, 4, 5, 6}),
		})
		if err != nil {
			t.Fatalf("PutTensor(A): %v", err)
		}
		putW, err := client.PutTensor(ctx, &pb.PutTensorRequest{
			SessionId: sid, Shape: []int64{3, 2}, Dtype: "float32", Data: encodeFloat32Slice([]float32{1, -2, 0.5, 1.5, -1, 0.25}),
		})
		if err != nil {
			t.Fatalf("PutTensor(W): %v", err)
		}
		putB, err := client.PutTensor(ctx, &pb.PutTensorRequest{
			SessionId: sid, Shape: []int64{2, 2}, Dtype: "float32", Data: encodeFloat32Slice([]float32{0.5, -0.5, 1, 2}),
		})
		if err != nil {
			t.Fatalf("PutTensor(B): %v", err)
		}

		mmResp, err := client.RunOp(ctx, &pb.RunOpRequest{
			SessionId: sid,
			Op:        "aten.mm.default",
			Args: []*pb.OpArg{
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: putA.GetTensor().GetHandle()}},
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: putW.GetTensor().GetHandle()}},
			},
		})
		if err != nil {
			t.Fatalf("RunOp(aten.mm.default): %v", err)
		}
		addResp, err := client.RunOp(ctx, &pb.RunOpRequest{
			SessionId: sid,
			Op:        "aten.add.Tensor",
			Args: []*pb.OpArg{
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: mmResp.GetResult().GetTensor().GetHandle()}},
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: putB.GetTensor().GetHandle()}},
			},
		})
		if err != nil {
			t.Fatalf("RunOp(aten.add.Tensor): %v", err)
		}

		got, err := client.GetTensor(ctx, &pb.GetTensorRequest{
			SessionId: sid,
			Handle:    addResp.GetResult().GetTensor().GetHandle(),
		})
		if err != nil {
			t.Fatalf("GetTensor: %v", err)
		}
		vals := decodeFloat32Slice(got.GetData())
		want := []float32{-0.5, 1.25, 1.5, 3.0}
		for i, w := range want {
			if math.Abs(float64(vals[i]-w)) > 1e-5 {
				t.Fatalf("vals[%d] = %v, want %v (all=%v)", i, vals[i], w, vals)
			}
		}

		freeResp, err := client.FreeTensors(ctx, &pb.FreeTensorsRequest{
			SessionId: sid,
			Handles:   []uint64{mmResp.GetResult().GetTensor().GetHandle()},
		})
		if err != nil || freeResp.GetFreedCount() != 1 {
			t.Fatalf("FreeTensors = (%+v, %v), want (freed=1, nil)", freeResp, err)
		}

		closeResp, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid})
		if err != nil || closeResp.GetFreedTensors() != 4 {
			t.Fatalf("CloseSession = (%+v, %v), want (freed=4, nil)", closeResp, err)
		}

		if _, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: addResp.GetResult().GetTensor().GetHandle()}); status.Code(err) != codes.NotFound {
			t.Fatalf("GetTensor after CloseSession code = %v, want NotFound", status.Code(err))
		}
	}

	t.Run("plaintext", func(t *testing.T) { runCase(t, false) })
	t.Run("mtls", func(t *testing.T) { runCase(t, true) })
}
