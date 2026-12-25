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
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type mockTPRank struct {
	pb.TensorWorkerClient

	mu           sync.Mutex
	sessionID    string
	nextTensor   uint64
	nextFunc     uint64
	tensors      map[uint64][]int64
	funcs        map[uint64]*pb.DefineFunctionRequest
	sliceOps     []*pb.BatchOp
	freedTensors []uint64
	freedFuncs   []uint64
	syncCount    int
	closed       bool
	failErr      map[string]error
	onCall       func(context.Context)
}

func newMockTPRank(sid string, start uint64) *mockTPRank {
	return &mockTPRank{
		sessionID: sid, nextTensor: start, nextFunc: start,
		tensors: map[uint64][]int64{}, funcs: map[uint64]*pb.DefineFunctionRequest{}, failErr: map[string]error{},
	}
}

func (m *mockTPRank) call(method, sid string, fn func() error) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err, ok := m.failErr[method]; ok {
		delete(m.failErr, method)
		return err
	}
	if sid != m.sessionID {
		return status.Errorf(codes.NotFound, "unexpected session %q", sid)
	}
	return fn()
}

func (m *mockTPRank) PutTensor(_ context.Context, req *pb.PutTensorRequest, _ ...grpc.CallOption) (*pb.PutTensorResponse, error) {
	var resp *pb.PutTensorResponse
	err := m.call("PutTensor", req.GetSessionId(), func() error {
		m.nextTensor++
		m.tensors[m.nextTensor] = slices.Clone(req.GetShape())
		resp = &pb.PutTensorResponse{Tensor: &pb.TensorMeta{Handle: m.nextTensor, Shape: slices.Clone(req.GetShape()), Dtype: req.GetDtype()}}
		return nil
	})
	return resp, err
}

func (m *mockTPRank) GetTensor(_ context.Context, req *pb.GetTensorRequest, _ ...grpc.CallOption) (*pb.GetTensorResponse, error) {
	var resp *pb.GetTensorResponse
	err := m.call("GetTensor", req.GetSessionId(), func() error {
		shape, ok := m.tensors[req.GetHandle()]
		if !ok {
			return status.Errorf(codes.NotFound, "tensor %d not found", req.GetHandle())
		}
		resp = &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Handle: req.GetHandle(), Shape: slices.Clone(shape), Dtype: "float32"}}
		return nil
	})
	return resp, err
}

func (m *mockTPRank) RunOp(_ context.Context, req *pb.RunOpRequest, _ ...grpc.CallOption) (*pb.RunOpResponse, error) {
	var resp *pb.RunOpResponse
	err := m.call("RunOp", req.GetSessionId(), func() error {
		m.nextTensor++
		m.tensors[m.nextTensor] = []int64{4, 6}
		resp = &pb.RunOpResponse{Result: &pb.OpResult{Kind: &pb.OpResult_Tensor{Tensor: &pb.TensorMeta{Handle: m.nextTensor, Shape: []int64{4, 6}, Dtype: "float32"}}}}
		return nil
	})
	return resp, err
}

func (m *mockTPRank) RunOps(_ context.Context, req *pb.RunOpsRequest, _ ...grpc.CallOption) (*pb.RunOpsResponse, error) {
	var resp *pb.RunOpsResponse
	err := m.call("RunOps", req.GetSessionId(), func() error {
		results := make([]*pb.OpResult, len(req.GetOps()))
		for i, op := range req.GetOps() {
			srcShape, ok := m.tensors[op.GetArgs()[0].GetTensorHandle()]
			if op.GetOp() != "aten.narrow.default" || !ok {
				return status.Errorf(codes.InvalidArgument, "unexpected op %q", op.GetOp())
			}
			outShape := slices.Clone(srcShape)
			outShape[op.GetArgs()[1].GetIntVal()] = op.GetArgs()[3].GetIntVal()
			m.nextTensor++
			m.tensors[m.nextTensor] = outShape
			m.sliceOps = append(m.sliceOps, proto.CloneOf(op))
			results[i] = &pb.OpResult{Kind: &pb.OpResult_Tensor{Tensor: &pb.TensorMeta{Handle: m.nextTensor, Shape: outShape, Dtype: "float32"}}}
		}
		resp = &pb.RunOpsResponse{Results: results}
		return nil
	})
	return resp, err
}

func (m *mockTPRank) FreeTensors(_ context.Context, req *pb.FreeTensorsRequest, _ ...grpc.CallOption) (*pb.FreeTensorsResponse, error) {
	err := m.call("FreeTensors", req.GetSessionId(), func() error {
		for _, h := range req.GetHandles() {
			delete(m.tensors, h)
			m.freedTensors = append(m.freedTensors, h)
		}
		return nil
	})
	return &pb.FreeTensorsResponse{FreedCount: uint64(len(req.GetHandles()))}, err
}

func (m *mockTPRank) Sync(_ context.Context, req *pb.SyncRequest, _ ...grpc.CallOption) (*pb.SyncResponse, error) {
	return &pb.SyncResponse{}, m.call("Sync", req.GetSessionId(), func() error { m.syncCount++; return nil })
}

func (m *mockTPRank) DefineFunction(_ context.Context, req *pb.DefineFunctionRequest, _ ...grpc.CallOption) (*pb.DefineFunctionResponse, error) {
	var resp *pb.DefineFunctionResponse
	err := m.call("DefineFunction", req.GetSessionId(), func() error {
		for _, bh := range req.GetBoundInputHandles() {
			if _, ok := m.tensors[bh]; !ok {
				return status.Errorf(codes.NotFound, "bound handle %d not found", bh)
			}
		}
		m.nextFunc++
		m.funcs[m.nextFunc] = proto.CloneOf(req)
		resp = &pb.DefineFunctionResponse{Handle: m.nextFunc, Name: req.GetName(), NumInputs: req.GetNumInputs(), NumOutputs: uint32(len(req.GetOutputSlots()))}
		return nil
	})
	return resp, err
}

func (m *mockTPRank) CallFunction(ctx context.Context, req *pb.CallFunctionRequest, _ ...grpc.CallOption) (*pb.CallFunctionResponse, error) {
	m.mu.Lock()
	hook := m.onCall
	m.mu.Unlock()
	if hook != nil {
		hook(ctx)
	}
	var resp *pb.CallFunctionResponse
	err := m.call("CallFunction", req.GetSessionId(), func() error {
		if _, ok := m.funcs[req.GetHandle()]; !ok {
			return status.Errorf(codes.NotFound, "function %d not found", req.GetHandle())
		}
		m.nextTensor++
		m.tensors[m.nextTensor] = []int64{4, 6}
		resp = &pb.CallFunctionResponse{Outputs: []*pb.TensorMeta{{Handle: m.nextTensor, Shape: []int64{4, 6}, Dtype: "float32"}}}
		return nil
	})
	return resp, err
}

func (m *mockTPRank) FreeFunctions(_ context.Context, req *pb.FreeFunctionsRequest, _ ...grpc.CallOption) (*pb.FreeFunctionsResponse, error) {
	err := m.call("FreeFunctions", req.GetSessionId(), func() error {
		for _, h := range req.GetHandles() {
			delete(m.funcs, h)
			m.freedFuncs = append(m.freedFuncs, h)
		}
		return nil
	})
	return &pb.FreeFunctionsResponse{FreedCount: uint64(len(req.GetHandles()))}, err
}

func (m *mockTPRank) CloseSession(_ context.Context, req *pb.CloseSessionRequest, _ ...grpc.CallOption) (*pb.CloseSessionResponse, error) {
	var resp *pb.CloseSessionResponse
	err := m.call("CloseSession", req.GetSessionId(), func() error {
		m.closed = true
		resp = &pb.CloseSessionResponse{FreedTensors: uint64(len(m.tensors)), FreedFunctions: uint64(len(m.funcs))}
		return nil
	})
	return resp, err
}

func testTPMLPGraph(t *testing.T, bound []uint64) *pb.DefineFunctionRequest {
	t.Helper()
	req := parseATenGraph(t, `%x: f32[4, 6]
		bound %wu: f32[8, 6]
		bound %wd: f32[6, 8]
		bound %bd: f32[6]
		%wut: f32[6, 8] = aten.t.default(%wu)
		%up: f32[4, 8] = aten.mm.default(%x, %wut)
		%act: f32[4, 8] = aten.silu.default(%up)
		%wdt: f32[8, 6] = aten.t.default(%wd)
		%out: f32[4, 6] = aten.addmm.default(%bd, %act, %wdt)
		return %out`)
	req.BoundInputHandles = slices.Clone(bound)
	return req
}

func TestTPSessionGroup_ShardedDefineParallelCallAndCleanup(t *testing.T) {
	ctx := t.Context()
	r0, r1 := newMockTPRank("r0-sess", 10), newMockTPRank("r1-sess", 200)
	group, err := NewTPSessionGroup("tp-sess", []TPRankSession{{Client: r0, SessionID: "r0-sess"}, {Client: r1, SessionID: "r1-sess"}}, false)
	if err != nil {
		t.Fatalf("NewTPSessionGroup: %v", err)
	}
	srv := NewServer(nil, "", "", "")
	if err := srv.RegisterTPSession(group); err != nil {
		t.Fatalf("RegisterTPSession: %v", err)
	}

	put := func(shape ...int64) uint64 {
		resp, err := srv.PutTensor(ctx, &pb.PutTensorRequest{SessionId: "tp-sess", Shape: shape, Dtype: "float32"})
		if err != nil {
			t.Fatalf("PutTensor(%v): %v", shape, err)
		}
		return resp.GetTensor().GetHandle()
	}
	hWU, hWD, hBD := put(8, 6), put(6, 8), put(6)
	dynResp, err := srv.RunOp(ctx, &pb.RunOpRequest{SessionId: "tp-sess", Op: "aten.zeros.default"})
	if err != nil {
		t.Fatalf("RunOp: %v", err)
	}
	hX := dynResp.GetResult().GetTensor().GetHandle()

	defReq := testTPMLPGraph(t, []uint64{hWU, hWD, hBD})
	defReq.SessionId = "tp-sess"
	defResp, err := srv.DefineFunction(ctx, defReq)
	if err != nil {
		t.Fatalf("DefineFunction: %v", err)
	}

	for rankIdx, m := range []*mockTPRank{r0, r1} {
		if len(m.sliceOps) != 2 {
			t.Fatalf("rank %d: got %d slice ops, want 2", rankIdx, len(m.sliceOps))
		}
		if got := []int64{m.sliceOps[0].GetArgs()[1].GetIntVal(), m.sliceOps[0].GetArgs()[2].GetIntVal(), m.sliceOps[0].GetArgs()[3].GetIntVal()}; !slices.Equal(got, []int64{0, int64(rankIdx * 4), 4}) {
			t.Fatalf("rank %d wu slice = %v, want [0 %d 4]", rankIdx, got, rankIdx*4)
		}
		if got := []int64{m.sliceOps[1].GetArgs()[1].GetIntVal(), m.sliceOps[1].GetArgs()[2].GetIntVal(), m.sliceOps[1].GetArgs()[3].GetIntVal()}; !slices.Equal(got, []int64{1, int64(rankIdx * 4), 4}) {
			t.Fatalf("rank %d wd slice = %v, want [1 %d 4]", rankIdx, got, rankIdx*4)
		}
		var defined *pb.DefineFunctionRequest
		for _, req := range m.funcs {
			defined = req
		}
		if !slices.Contains(opNamesOf(defined), TPAllReduceSumOp) ||
			!slices.Equal(m.tensors[defined.GetBoundInputHandles()[0]], []int64{4, 6}) ||
			!slices.Equal(m.tensors[defined.GetBoundInputHandles()[1]], []int64{6, 4}) ||
			!slices.Equal(m.tensors[defined.GetBoundInputHandles()[2]], []int64{6}) {
			t.Fatalf("rank %d: unexpected defined function or bound shapes", rankIdx)
		}
	}

	// Barrier proves CallFunction executes all ranks concurrently.
	var arrived sync.WaitGroup
	arrived.Add(2)
	release := make(chan struct{})
	barrier := func(callCtx context.Context) {
		arrived.Done()
		select {
		case <-release:
		case <-callCtx.Done():
		}
	}
	r0.onCall, r1.onCall = barrier, barrier
	go func() { arrived.Wait(); close(release) }()

	callCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	callResp, err := srv.CallFunction(callCtx, &pb.CallFunctionRequest{SessionId: "tp-sess", Handle: defResp.GetHandle(), InputHandles: []uint64{hX}})
	if err != nil || len(callResp.GetOutputs()) != 1 {
		t.Fatalf("CallFunction err=%v outputs=%+v", err, callResp.GetOutputs())
	}
	if _, err := srv.GetTensor(ctx, &pb.GetTensorRequest{SessionId: "tp-sess", Handle: callResp.GetOutputs()[0].GetHandle()}); err != nil {
		t.Fatalf("GetTensor: %v", err)
	}
	if _, err := srv.Sync(ctx, &pb.SyncRequest{SessionId: "tp-sess"}); err != nil || r0.syncCount != 1 || r1.syncCount != 1 {
		t.Fatalf("Sync err=%v counts=(%d,%d)", err, r0.syncCount, r1.syncCount)
	}

	if _, err := srv.FreeFunctions(ctx, &pb.FreeFunctionsRequest{SessionId: "tp-sess", Handles: []uint64{defResp.GetHandle()}}); err != nil {
		t.Fatalf("FreeFunctions: %v", err)
	}
	for rankIdx, m := range []*mockTPRank{r0, r1} {
		if len(m.funcs) != 0 || len(m.freedTensors) != 2 {
			t.Fatalf("rank %d after FreeFunctions: funcs=%d freedTensors=%v", rankIdx, len(m.funcs), m.freedTensors)
		}
	}

	r0.onCall, r1.onCall = nil, nil
	if _, err := srv.DefineFunction(ctx, defReq); err != nil {
		t.Fatalf("second DefineFunction: %v", err)
	}
	if _, err := srv.FreeTensors(ctx, &pb.FreeTensorsRequest{SessionId: "tp-sess", Handles: []uint64{hX}}); err != nil {
		t.Fatalf("FreeTensors: %v", err)
	}
	if _, err := srv.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: "tp-sess"}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}
	for rankIdx, m := range []*mockTPRank{r0, r1} {
		if !m.closed || len(m.freedTensors) != 5 {
			t.Fatalf("rank %d after CloseSession: closed=%v freedTensors=%v", rankIdx, m.closed, m.freedTensors)
		}
	}
}

func TestTPSessionGroup_FallbackAndErrorPropagation(t *testing.T) {
	ctx := t.Context()
	nonShardable := parseATenGraph(t, `%x: f32[4, 6]
		%y: f32[4, 6] = aten.add.Tensor(%x, %x)
		return %y`)

	if _, err := NewTPSessionGroup("bad", []TPRankSession{{Client: newMockTPRank("s0", 1), SessionID: "s0"}}, false); status.Code(err) != codes.InvalidArgument {
		t.Fatalf("worldSize=1 err=%v, want InvalidArgument", err)
	}

	r0, r1 := newMockTPRank("s0", 1), newMockTPRank("s1", 1)
	strict, err := NewTPSessionGroup("strict", []TPRankSession{{Client: r0, SessionID: "s0"}, {Client: r1, SessionID: "s1"}}, true)
	if err != nil {
		t.Fatalf("NewTPSessionGroup: %v", err)
	}
	if _, err := strict.DefineFunction(ctx, nonShardable); status.Code(err) != codes.FailedPrecondition || len(r0.funcs) != 0 {
		t.Fatalf("strict DefineFunction err=%v funcs=%d", err, len(r0.funcs))
	}

	flex, err := NewTPSessionGroup("flex", []TPRankSession{{Client: r0, SessionID: "s0"}, {Client: r1, SessionID: "s1"}}, false)
	if err != nil {
		t.Fatalf("NewTPSessionGroup: %v", err)
	}
	fnResp, err := flex.DefineFunction(ctx, nonShardable)
	if err != nil || len(r0.sliceOps) != 0 || len(r1.sliceOps) != 0 {
		t.Fatalf("replicated fallback err=%v slices=(%d,%d)", err, len(r0.sliceOps), len(r1.sliceOps))
	}

	r1.failErr["CallFunction"] = status.Error(codes.Internal, "rank1 boom")
	if _, err := flex.CallFunction(ctx, &pb.CallFunctionRequest{Handle: fnResp.GetHandle(), InputHandles: []uint64{1}}); status.Code(err) != codes.Internal || !strings.Contains(err.Error(), "tp rank 1") {
		t.Fatalf("CallFunction failure err=%v, want Internal from rank 1", err)
	}

	w0, _ := flex.PutTensor(ctx, &pb.PutTensorRequest{Shape: []int64{8, 6}, Dtype: "float32"})
	w1, _ := flex.PutTensor(ctx, &pb.PutTensorRequest{Shape: []int64{6, 8}, Dtype: "float32"})
	b0, _ := flex.PutTensor(ctx, &pb.PutTensorRequest{Shape: []int64{6}, Dtype: "float32"})
	r1.failErr["DefineFunction"] = status.Error(codes.ResourceExhausted, "oom")
	if _, err := flex.DefineFunction(ctx, testTPMLPGraph(t, []uint64{w0.GetTensor().GetHandle(), w1.GetTensor().GetHandle(), b0.GetTensor().GetHandle()})); status.Code(err) != codes.ResourceExhausted {
		t.Fatalf("DefineFunction failure err=%v, want ResourceExhausted", err)
	}
	if len(r0.freedFuncs) != 1 || len(r0.freedTensors) != 2 || len(r1.freedTensors) != 2 {
		t.Fatalf("rollback incomplete: r0 freedFuncs=%v freedTensors=%v, r1 freedTensors=%v", r0.freedFuncs, r0.freedTensors, r1.freedTensors)
	}
}
