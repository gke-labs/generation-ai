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
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/textlogger"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type mockTPRank struct {
	pb.TensorWorkerClient
	mu           sync.Mutex
	sid          string
	nextT, nextF uint64
	tensors      map[uint64][]int64
	dtypes       map[uint64]string
	funcs        map[uint64]*pb.DefineFunctionRequest
	sliceOps     []*pb.BatchOp
	sliceOut     []uint64
	freedT       []uint64
	freedF       []uint64
	syncs        int
	statsCalls   int
	statsResp    *pb.GetSessionStatsResponse
	closed       bool
	failErr      map[string]error
	onPut        func(context.Context) error
	onDefine     func(context.Context)
	onCall       func(context.Context)
	callReqs     []*pb.CallFunctionRequest
	callSpec     func(*pb.CallFunctionRequest) *pb.SpeculationRunStats
	zeroSliceIdx int
	extraCallOut bool
}

func newMockTPRank(sid string, start uint64) *mockTPRank {
	return &mockTPRank{
		sid: sid, nextT: start, nextF: start, zeroSliceIdx: -1,
		tensors: map[uint64][]int64{}, dtypes: map[uint64]string{},
		funcs: map[uint64]*pb.DefineFunctionRequest{}, failErr: map[string]error{},
	}
}

func (m *mockTPRank) allocTDtype(shape []int64, dtype string) *pb.TensorMeta {
	if dtype == "" {
		dtype = "float32"
	}
	m.nextT++
	m.tensors[m.nextT] = slices.Clone(shape)
	m.dtypes[m.nextT] = dtype
	return &pb.TensorMeta{Handle: m.nextT, Shape: slices.Clone(shape), Dtype: dtype}
}

func (m *mockTPRank) allocT(shape []int64) *pb.TensorMeta { return m.allocTDtype(shape, "float32") }

func mockRPC[T any](m *mockTPRank, method, sid string, fn func() (T, error)) (T, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	var zero T
	if err, ok := m.failErr[method]; ok {
		delete(m.failErr, method)
		return zero, err
	}
	if sid != m.sid {
		return zero, status.Errorf(codes.NotFound, "unexpected session %q", sid)
	}
	return fn()
}

func (m *mockTPRank) PutTensor(ctx context.Context, req *pb.PutTensorRequest, _ ...grpc.CallOption) (*pb.PutTensorResponse, error) {
	m.mu.Lock()
	hook := m.onPut
	m.mu.Unlock()
	if hook != nil {
		if err := hook(ctx); err != nil {
			return nil, err
		}
	}
	return mockRPC(m, "PutTensor", req.GetSessionId(), func() (*pb.PutTensorResponse, error) {
		return &pb.PutTensorResponse{Tensor: m.allocTDtype(req.GetShape(), req.GetDtype())}, nil
	})
}

func (m *mockTPRank) GetTensor(_ context.Context, req *pb.GetTensorRequest, _ ...grpc.CallOption) (*pb.GetTensorResponse, error) {
	return mockRPC(m, "GetTensor", req.GetSessionId(), func() (*pb.GetTensorResponse, error) {
		shape, ok := m.tensors[req.GetHandle()]
		if !ok && req.GetHandle() < tpClientHandleMin {
			return nil, status.Errorf(codes.NotFound, "tensor %d not found", req.GetHandle())
		}
		return &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Handle: req.GetHandle(), Shape: slices.Clone(shape), Dtype: "float32"}}, nil
	})
}

func (m *mockTPRank) RunOp(_ context.Context, req *pb.RunOpRequest, _ ...grpc.CallOption) (*pb.RunOpResponse, error) {
	return mockRPC(m, "RunOp", req.GetSessionId(), func() (*pb.RunOpResponse, error) {
		return &pb.RunOpResponse{Result: &pb.OpResult{Kind: &pb.OpResult_Tensor{Tensor: m.allocT([]int64{4, 6})}}}, nil
	})
}

func (m *mockTPRank) RunOps(_ context.Context, req *pb.RunOpsRequest, _ ...grpc.CallOption) (*pb.RunOpsResponse, error) {
	return mockRPC(m, "RunOps", req.GetSessionId(), func() (*pb.RunOpsResponse, error) {
		results := make([]*pb.OpResult, len(req.GetOps()))
		for i, op := range req.GetOps() {
			var shape []int64
			var dtype string
			switch op.GetOp() {
			case "aten.narrow.default":
				h := op.GetArgs()[0].GetTensorHandle()
				src, ok := m.tensors[h]
				if !ok {
					return nil, status.Errorf(codes.NotFound, "narrow handle %d not found", h)
				}
				shape, dtype = slices.Clone(src), m.dtypes[h]
				shape[op.GetArgs()[1].GetIntVal()] = op.GetArgs()[3].GetIntVal()
			case "aten.clone.default":
				if err, ok := m.failErr["RunOps:clone"]; ok {
					delete(m.failErr, "RunOps:clone")
					return nil, err
				}
				h := op.GetArgs()[0].GetTensorHandle()
				src, ok := m.tensors[h]
				if !ok {
					return nil, status.Errorf(codes.NotFound, "clone handle %d not found", h)
				}
				shape, dtype = slices.Clone(src), m.dtypes[h]
			case "aten.view.dtype":
				dtype = op.GetArgs()[1].GetDtypeVal()
				if err, ok := m.failErr["RunOps:view:"+dtype]; ok {
					delete(m.failErr, "RunOps:view:"+dtype)
					return nil, err
				}
				h := op.GetArgs()[0].GetTensorHandle()
				src, ok := m.tensors[h]
				if !ok {
					return nil, status.Errorf(codes.NotFound, "view handle %d not found", h)
				}
				shape = slices.Clone(src)
			case "aten.cat.default":
				if err, ok := m.failErr["RunOps:cat"]; ok {
					delete(m.failErr, "RunOps:cat")
					return nil, err
				}
				items := op.GetArgs()[0].GetSequenceVal().GetItems()
				dim := int(op.GetArgs()[1].GetIntVal())
				if len(items) == 0 {
					return nil, status.Error(codes.InvalidArgument, "cat requires inputs")
				}
				for j, it := range items {
					h := it.GetTensorHandle()
					s, ok := m.tensors[h]
					if !ok {
						return nil, status.Errorf(codes.NotFound, "cat handle %d not found", h)
					}
					if m.dtypes[h] == float8E8M0Dtype {
						return nil, status.Error(codes.Internal, `NotImplementedError: "cat_cuda" not implemented for 'Float8_e8m0fnu'`)
					}
					if j == 0 {
						shape, dtype = slices.Clone(s), m.dtypes[h]
					} else {
						shape[dim] += s[dim]
					}
				}
			default:
				return nil, status.Errorf(codes.InvalidArgument, "unexpected op %q", op.GetOp())
			}
			m.sliceOps = append(m.sliceOps, proto.CloneOf(op))
			if i == m.zeroSliceIdx {
				m.zeroSliceIdx = -1
				m.sliceOut = append(m.sliceOut, 0)
				results[i] = &pb.OpResult{Kind: &pb.OpResult_Tensor{Tensor: &pb.TensorMeta{Handle: 0}}}
				continue
			}
			meta := m.allocTDtype(shape, dtype)
			m.sliceOut = append(m.sliceOut, meta.GetHandle())
			results[i] = &pb.OpResult{Kind: &pb.OpResult_Tensor{Tensor: meta}}
		}
		for _, h := range req.GetFreeHandles() {
			delete(m.tensors, h)
			delete(m.dtypes, h)
			m.freedT = append(m.freedT, h)
		}
		return &pb.RunOpsResponse{Results: results}, nil
	})
}

func (m *mockTPRank) FreeTensors(_ context.Context, req *pb.FreeTensorsRequest, _ ...grpc.CallOption) (*pb.FreeTensorsResponse, error) {
	return mockRPC(m, "FreeTensors", req.GetSessionId(), func() (*pb.FreeTensorsResponse, error) {
		for _, h := range req.GetHandles() {
			delete(m.tensors, h)
			delete(m.dtypes, h)
			m.freedT = append(m.freedT, h)
		}
		return &pb.FreeTensorsResponse{}, nil
	})
}

func (m *mockTPRank) Sync(_ context.Context, req *pb.SyncRequest, _ ...grpc.CallOption) (*pb.SyncResponse, error) {
	return mockRPC(m, "Sync", req.GetSessionId(), func() (*pb.SyncResponse, error) { m.syncs++; return &pb.SyncResponse{}, nil })
}

func (m *mockTPRank) DefineFunction(ctx context.Context, req *pb.DefineFunctionRequest, _ ...grpc.CallOption) (*pb.DefineFunctionResponse, error) {
	m.mu.Lock()
	hook := m.onDefine
	m.mu.Unlock()
	if hook != nil {
		hook(ctx)
	}
	return mockRPC(m, "DefineFunction", req.GetSessionId(), func() (*pb.DefineFunctionResponse, error) {
		for _, bh := range req.GetBoundInputHandles() {
			if _, ok := m.tensors[bh]; !ok {
				return nil, status.Errorf(codes.NotFound, "bound handle %d not found", bh)
			}
		}
		m.nextF++
		m.funcs[m.nextF] = proto.CloneOf(req)
		return &pb.DefineFunctionResponse{Handle: m.nextF}, nil
	})
}

func (m *mockTPRank) CallFunction(ctx context.Context, req *pb.CallFunctionRequest, _ ...grpc.CallOption) (*pb.CallFunctionResponse, error) {
	m.mu.Lock()
	hook := m.onCall
	m.mu.Unlock()
	if hook != nil {
		hook(ctx)
	}
	return mockRPC(m, "CallFunction", req.GetSessionId(), func() (*pb.CallFunctionResponse, error) {
		if _, ok := m.funcs[req.GetHandle()]; !ok {
			return nil, status.Errorf(codes.NotFound, "function %d not found", req.GetHandle())
		}
		m.callReqs = append(m.callReqs, proto.CloneOf(req))
		outs := []*pb.TensorMeta{m.allocT([]int64{4, 6})}
		if m.extraCallOut {
			m.extraCallOut = false
			outs = append(outs, m.allocT([]int64{4, 6}))
		}
		resp := &pb.CallFunctionResponse{Outputs: outs}
		if m.callSpec != nil {
			resp.Speculation = m.callSpec(req)
		}
		return resp, nil
	})
}

func (m *mockTPRank) FreeFunctions(_ context.Context, req *pb.FreeFunctionsRequest, _ ...grpc.CallOption) (*pb.FreeFunctionsResponse, error) {
	return mockRPC(m, "FreeFunctions", req.GetSessionId(), func() (*pb.FreeFunctionsResponse, error) {
		for _, h := range req.GetHandles() {
			delete(m.funcs, h)
			m.freedF = append(m.freedF, h)
		}
		return &pb.FreeFunctionsResponse{}, nil
	})
}

func (m *mockTPRank) GetSessionStats(_ context.Context, req *pb.GetSessionStatsRequest, _ ...grpc.CallOption) (*pb.GetSessionStatsResponse, error) {
	return mockRPC(m, "GetSessionStats", req.GetSessionId(), func() (*pb.GetSessionStatsResponse, error) {
		m.statsCalls++
		if m.statsResp != nil {
			return m.statsResp, nil
		}
		fns := make([]*pb.FunctionStatsInfo, 0, len(m.funcs))
		for h, def := range m.funcs {
			fns = append(fns, &pb.FunctionStatsInfo{Handle: h, Name: def.GetName(), CallCount: 1})
		}
		return &pb.GetSessionStatsResponse{
			SessionId:     m.sid,
			LiveTensors:   uint64(len(m.tensors)),
			LiveFunctions: uint64(len(m.funcs)),
			Functions:     fns,
		}, nil
	})
}

func (m *mockTPRank) CloseSession(_ context.Context, req *pb.CloseSessionRequest, _ ...grpc.CallOption) (*pb.CloseSessionResponse, error) {
	return mockRPC(m, "CloseSession", req.GetSessionId(), func() (*pb.CloseSessionResponse, error) { m.closed = true; return &pb.CloseSessionResponse{}, nil })
}

func isContiguousCloneOp(op *pb.BatchOp) bool {
	return op.GetOp() == "aten.clone.default" &&
		len(op.GetArgs()) == 1 &&
		op.GetArgs()[0].GetTensorHandle() != 0 &&
		len(op.GetKwargs()) == 1 &&
		op.GetKwargs()[0].GetName() == "memory_format" &&
		op.GetKwargs()[0].GetValue().GetMemoryFormatVal() == "contiguous_format"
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
	ctx, sid := t.Context(), "tp:0" // colon verifies Server.CloseSession checks tpSessions before serving IDs
	r0, r1 := newMockTPRank("r0-sess", 10), newMockTPRank("r1-sess", 200)
	group, err := NewTPSessionGroup(sid, []TPRankSession{{Client: r0, SessionID: "r0-sess"}, {Client: r1, SessionID: "r1-sess"}}, "", false)
	if err != nil {
		t.Fatalf("NewTPSessionGroup: %v", err)
	}
	srv := NewServer(nil, "", "", "")
	if err := srv.RegisterTPSession(group); err != nil {
		t.Fatalf("RegisterTPSession: %v", err)
	}
	put := func(shape ...int64) uint64 {
		resp, err := srv.PutTensor(ctx, &pb.PutTensorRequest{SessionId: sid, Shape: shape, Dtype: "float32"})
		if err != nil {
			t.Fatalf("PutTensor(%v): %v", shape, err)
		}
		return resp.GetTensor().GetHandle()
	}
	hWU, hWD, hBD := put(8, 6), put(6, 8), put(6)
	dynResp, err := srv.RunOp(ctx, &pb.RunOpRequest{SessionId: sid, Op: "aten.zeros.default"})
	if err != nil {
		t.Fatalf("RunOp: %v", err)
	}
	hX := dynResp.GetResult().GetTensor().GetHandle()

	defReq := testTPMLPGraph(t, []uint64{hWU, hWD, hBD})
	defReq.SessionId = sid
	defResp, err := srv.DefineFunction(ctx, defReq)
	if err != nil {
		t.Fatalf("DefineFunction: %v", err)
	}
	for rankIdx, m := range []*mockTPRank{r0, r1} {
		if len(m.sliceOps) != 4 {
			t.Fatalf("rank %d: got %d slice ops, want 4 (2 narrow + 2 clone)", rankIdx, len(m.sliceOps))
		}
		for i, want := range [][3]int64{{0, int64(rankIdx * 4), 4}, {1, int64(rankIdx * 4), 4}} {
			got := [3]int64{m.sliceOps[i].GetArgs()[1].GetIntVal(), m.sliceOps[i].GetArgs()[2].GetIntVal(), m.sliceOps[i].GetArgs()[3].GetIntVal()}
			if m.sliceOps[i].GetOp() != "aten.narrow.default" || got != want {
				t.Fatalf("rank %d slice[%d] = %s %v, want aten.narrow.default %v", rankIdx, i, m.sliceOps[i].GetOp(), got, want)
			}
		}
		for i := 2; i < 4; i++ {
			op := m.sliceOps[i]
			if !isContiguousCloneOp(op) {
				t.Fatalf("rank %d slice[%d] = %v, want aten.clone.default(..., memory_format=contiguous_format)", rankIdx, i, op)
			}
			narrowH := op.GetArgs()[0].GetTensorHandle()
			if _, alive := m.tensors[narrowH]; alive {
				t.Fatalf("rank %d temporary narrow handle %d was not freed", rankIdx, narrowH)
			}
		}
		// 3 uploaded weights + hX + 2 materialized shards = 6 live tensors (2 temp narrow handles freed).
		if len(m.tensors) != 6 || len(m.freedT) != 2 {
			t.Fatalf("rank %d after DefineFunction: live=%d freedT=%v, want live=6 freed=2", rankIdx, len(m.tensors), m.freedT)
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
	r0.onCall = func(c context.Context) {
		arrived.Done()
		select {
		case <-release:
		case <-c.Done():
		}
	}
	r1.onCall = r0.onCall
	go func() { arrived.Wait(); close(release) }()

	callCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	callResp, err := srv.CallFunction(callCtx, &pb.CallFunctionRequest{SessionId: sid, Handle: defResp.GetHandle(), InputHandles: []uint64{hX}})
	if err != nil || len(callResp.GetOutputs()) != 1 {
		t.Fatalf("CallFunction err=%v outputs=%+v", err, callResp.GetOutputs())
	}
	if _, err := srv.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: callResp.GetOutputs()[0].GetHandle()}); err != nil {
		t.Fatalf("GetTensor: %v", err)
	}
	if _, err := srv.Sync(ctx, &pb.SyncRequest{SessionId: sid}); err != nil || r0.syncs != 1 || r1.syncs != 1 {
		t.Fatalf("Sync err=%v counts=(%d,%d)", err, r0.syncs, r1.syncs)
	}
	if _, err := srv.FreeFunctions(ctx, &pb.FreeFunctionsRequest{SessionId: sid, Handles: []uint64{defResp.GetHandle()}}); err != nil {
		t.Fatalf("FreeFunctions: %v", err)
	}
	for rankIdx, m := range []*mockTPRank{r0, r1} {
		if len(m.funcs) != 0 || len(m.freedT) != 4 {
			t.Fatalf("rank %d after FreeFunctions: funcs=%d freedT=%v", rankIdx, len(m.funcs), m.freedT)
		}
	}

	r0.onCall, r1.onCall = nil, nil
	if _, err := srv.DefineFunction(ctx, defReq); err != nil {
		t.Fatalf("second DefineFunction: %v", err)
	}
	if _, err := srv.FreeTensors(ctx, &pb.FreeTensorsRequest{SessionId: sid, Handles: []uint64{hX}}); err != nil {
		t.Fatalf("FreeTensors: %v", err)
	}
	if _, err := srv.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}
	for rankIdx, m := range []*mockTPRank{r0, r1} {
		if !m.closed || len(m.freedT) != 9 {
			t.Fatalf("rank %d after CloseSession: closed=%v freedT=%v", rankIdx, m.closed, m.freedT)
		}
	}
}

func TestTPSessionGroup_FallbackHandleIsolationAndRollback(t *testing.T) {
	ctx := t.Context()
	nonShardable := parseATenGraph(t, `%x: f32[4, 6]
		%y: f32[4, 6] = aten.add.Tensor(%x, %x)
		return %y`)
	if _, err := NewTPSessionGroup("bad", []TPRankSession{{Client: newMockTPRank("s0", 1), SessionID: "s0"}}, "", false); status.Code(err) != codes.InvalidArgument {
		t.Fatalf("worldSize=1 err=%v, want InvalidArgument", err)
	}

	r0, r1 := newMockTPRank("s0", 10), newMockTPRank("s1", 200)
	ranks := []TPRankSession{{Client: r0, SessionID: "s0"}, {Client: r1, SessionID: "s1"}}
	strict, err := NewTPSessionGroup("strict", ranks, "", true)
	if err != nil {
		t.Fatalf("NewTPSessionGroup(strict): %v", err)
	}
	if _, err := strict.DefineFunction(ctx, nonShardable); status.Code(err) != codes.FailedPrecondition || len(r0.funcs) != 0 {
		t.Fatalf("strict DefineFunction err=%v funcs=%d", err, len(r0.funcs))
	}

	flex, err := NewTPSessionGroup("flex", ranks, "", false)
	if err != nil {
		t.Fatalf("NewTPSessionGroup(flex): %v", err)
	}
	put := func(shape ...int64) uint64 {
		resp, err := flex.PutTensor(ctx, &pb.PutTensorRequest{Shape: shape, Dtype: "float32"})
		if err != nil {
			t.Fatalf("PutTensor(%v): %v", shape, err)
		}
		return resp.GetTensor().GetHandle()
	}
	hWU, hWD, hBD := put(8, 6), put(6, 8), put(6)
	fnResp, err := flex.DefineFunction(ctx, nonShardable)
	if err != nil || len(r0.sliceOps) != 0 {
		t.Fatalf("replicated fallback err=%v slices=%d", err, len(r0.sliceOps))
	}

	// Unknown server-range handles matching rank 1's live tensor/function (201) must be isolated.
	if _, err := flex.FreeTensors(ctx, &pb.FreeTensorsRequest{Handles: []uint64{201}}); err != nil {
		t.Fatalf("FreeTensors(unknown): %v", err)
	}
	if _, err := flex.FreeFunctions(ctx, &pb.FreeFunctionsRequest{Handles: []uint64{201}}); err != nil {
		t.Fatalf("FreeFunctions(unknown): %v", err)
	}
	if _, ok := r1.tensors[201]; !ok {
		t.Fatalf("unknown FreeTensors deleted live rank-1 tensor 201")
	}
	if _, ok := r1.funcs[201]; !ok {
		t.Fatalf("unknown FreeFunctions deleted live rank-1 func 201")
	}
	if _, err := flex.GetTensor(ctx, &pb.GetTensorRequest{Handle: 201}); status.Code(err) != codes.NotFound {
		t.Fatalf("GetTensor(unknown server handle) err=%v, want NotFound", err)
	}
	if _, err := flex.GetTensor(ctx, &pb.GetTensorRequest{Handle: tpClientHandleMin + 1}); err != nil {
		t.Fatalf("GetTensor(client handle): %v", err)
	}

	// Partial failures and output-count mismatch roll back surviving outputs on all ranks.
	r1.failErr["CallFunction"] = status.Error(codes.Internal, "rank1 boom")
	if _, err := flex.CallFunction(ctx, &pb.CallFunctionRequest{Handle: fnResp.GetHandle(), InputHandles: []uint64{hWU}}); status.Code(err) != codes.Internal || !strings.Contains(err.Error(), "tp rank 1") {
		t.Fatalf("CallFunction failure err=%v, want Internal from rank 1", err)
	}
	r1.extraCallOut = true
	if _, err := flex.CallFunction(ctx, &pb.CallFunctionRequest{Handle: fnResp.GetHandle(), InputHandles: []uint64{hWU}}); status.Code(err) != codes.Internal {
		t.Fatalf("CallFunction output mismatch err=%v, want Internal", err)
	}
	r1.failErr["RunOp"] = status.Error(codes.Internal, "op fail")
	if _, err := flex.RunOp(ctx, &pb.RunOpRequest{Op: "aten.zeros.default"}); status.Code(err) != codes.Internal {
		t.Fatalf("RunOp failure err=%v, want Internal", err)
	}
	// Canceled caller ctx during PutTensor still rolls back rank 0 handle.
	r0Done := make(chan struct{})
	r0.onPut = func(context.Context) error { close(r0Done); return nil }
	r1.onPut = func(c context.Context) error { <-c.Done(); return c.Err() }
	putCtx, cancelPut := context.WithCancel(ctx)
	go func() { <-r0Done; cancelPut() }()
	if _, err := flex.PutTensor(putCtx, &pb.PutTensorRequest{Shape: []int64{2}, Dtype: "float32"}); err == nil {
		t.Fatalf("canceled PutTensor succeeded unexpectedly")
	}
	r0.onPut, r1.onPut = nil, nil
	// Malformed slice response on rank 1 rolls back valid slices on BOTH ranks.
	r1.zeroSliceIdx = 1
	if _, err := flex.DefineFunction(ctx, testTPMLPGraph(t, []uint64{hWU, hWD, hBD})); status.Code(err) != codes.Internal {
		t.Fatalf("zero slice handle err=%v, want Internal", err)
	}
	// DefineFunction rank 1 failure rolls back rank 0 function and shard handles on both ranks.
	r1.failErr["DefineFunction"] = status.Error(codes.ResourceExhausted, "oom")
	if _, err := flex.DefineFunction(ctx, testTPMLPGraph(t, []uint64{hWU, hWD, hBD})); status.Code(err) != codes.ResourceExhausted {
		t.Fatalf("DefineFunction failure err=%v, want ResourceExhausted", err)
	}
	if len(r0.freedF) != 1 || len(r0.freedT) != 10 || len(r1.freedT) != 7 {
		t.Fatalf("rollback counts mismatch: r0 freedF=%v freedT=%v, r1 freedT=%v", r0.freedF, r0.freedT, r1.freedT)
	}
	if len(r0.tensors) != 3 || len(r1.tensors) != 3 {
		t.Fatalf("rollback leaked handles: r0 live=%d r1 live=%d, want 3 originals each", len(r0.tensors), len(r1.tensors))
	}
}

func TestTPSessionGroup_GetSessionStats(t *testing.T) {
	ctx, sid := t.Context(), "tp:stats" // colon verifies Server.GetSessionStats checks tpSessions before serving IDs
	r0, r1 := newMockTPRank("r0-stats", 10), newMockTPRank("r1-stats", 200)
	group, err := NewTPSessionGroup(sid, []TPRankSession{
		{Client: r0, SessionID: r0.sid},
		{Client: r1, SessionID: r1.sid},
	}, "cuda:0", false)
	if err != nil {
		t.Fatalf("NewTPSessionGroup: %v", err)
	}
	srv := NewServer(nil, "", "", "")
	if err := srv.RegisterTPSession(group); err != nil {
		t.Fatalf("RegisterTPSession: %v", err)
	}

	nonShardable := parseATenGraph(t, `%x: f32[4, 6]
		%y: f32[4, 6] = aten.add.Tensor(%x, %x)
		return %y`)
	nonShardable.SessionId = sid
	defA, err := srv.DefineFunction(ctx, nonShardable)
	if err != nil {
		t.Fatalf("DefineFunction(A): %v", err)
	}
	defB, err := srv.DefineFunction(ctx, nonShardable)
	if err != nil {
		t.Fatalf("DefineFunction(B): %v", err)
	}

	r0.statsResp = &pb.GetSessionStatsResponse{
		SessionId:     r0.sid,
		LiveTensors:   7,
		LiveFunctions: 2,
		Tiers: []*pb.TierOccupancyInfo{
			{Tier: "device", HandleCount: 7, Bytes: 4096},
		},
		Functions: []*pb.FunctionStatsInfo{
			{Handle: defA.GetHandle(), Name: "decode", CallCount: 5, CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED},
			{Handle: defB.GetHandle(), Name: "prefill", CallCount: 1, CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED},
		},
	}

	resp, err := srv.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid})
	if err != nil {
		t.Fatalf("GetSessionStats: %v", err)
	}
	if r0.statsCalls != 1 || r1.statsCalls != 0 {
		t.Fatalf("statsCalls = (%d, %d), want (1, 0)", r0.statsCalls, r1.statsCalls)
	}
	if resp.GetSessionId() != sid || resp.GetDevice() != "cuda:0" || resp.GetLiveTensors() != 7 || resp.GetLiveFunctions() != 2 {
		t.Fatalf("unexpected GetSessionStatsResponse header: %+v", resp)
	}
	if len(resp.GetTiers()) != 1 || resp.GetTiers()[0].GetBytes() != 4096 {
		t.Fatalf("unexpected tiers: %+v", resp.GetTiers())
	}
	if len(resp.GetFunctions()) != 2 || resp.GetFunctions()[0].GetHandle() != defA.GetHandle() || resp.GetFunctions()[0].GetName() != "decode" ||
		resp.GetFunctions()[1].GetHandle() != defB.GetHandle() || resp.GetFunctions()[1].GetName() != "prefill" {
		t.Fatalf("unexpected functions: %+v", resp.GetFunctions())
	}
	// Verify rank 0's response proto was not mutated in place.
	if r0.statsResp.GetSessionId() != r0.sid || r0.statsResp.GetDevice() != "" {
		t.Fatalf("GetSessionStats mutated rank 0 response in place: %+v", r0.statsResp)
	}

	// Rank 0 errors propagate with their gRPC status code and rank context.
	r0.failErr["GetSessionStats"] = status.Error(codes.Unavailable, "rank0 down")
	if _, err := srv.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid}); status.Code(err) != codes.Unavailable || !strings.Contains(err.Error(), "tp rank 0") {
		t.Fatalf("rank 0 error = %v, want Unavailable from tp rank 0", err)
	}

	// Closing the group directly returns NotFound without querying rank 0.
	callsBeforeClose := r0.statsCalls
	if _, err := group.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid}); err != nil {
		t.Fatalf("group.CloseSession: %v", err)
	}
	if _, err := srv.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid}); status.Code(err) != codes.NotFound {
		t.Fatalf("Server.GetSessionStats on closed group err = %v, want NotFound", err)
	}
	if _, err := group.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid}); status.Code(err) != codes.NotFound {
		t.Fatalf("group.GetSessionStats after close err = %v, want NotFound", err)
	}
	if r0.statsCalls != callsBeforeClose {
		t.Fatalf("closed GetSessionStats queried rank 0: calls=%d, want %d", r0.statsCalls, callsBeforeClose)
	}
}

type mockTPRankServer struct {
	pb.UnimplementedTensorWorkerServer
	rank                           *mockTPRank
	device                         string
	props                          *pb.DeviceProperties
	createDev, tpRank, tpWorldSize string
	onCreate                       func(context.Context) error
	onClose                        func(context.Context) error
	onStreamOpen                   func(context.Context) error
	onStreamFrame                  func(context.Context, uint64, *pb.StreamRequest) *pb.StreamErrorReply
	onStreamExit                   func()
	streamFrames                   []*pb.StreamRequest
	streamSyncSpecUpdates          func(uint64) []*pb.FunctionSpeculationUpdate
}

func (s *mockTPRankServer) setOnCreate(fn func(context.Context) error) {
	s.rank.mu.Lock()
	s.onCreate = fn
	s.rank.mu.Unlock()
}

func (s *mockTPRankServer) setOnClose(fn func(context.Context) error) {
	s.rank.mu.Lock()
	s.onClose = fn
	s.rank.mu.Unlock()
}

func (s *mockTPRankServer) setStreamHooks(
	onOpen func(context.Context) error,
	onFrame func(context.Context, uint64, *pb.StreamRequest) *pb.StreamErrorReply,
	onExit func(),
) {
	s.rank.mu.Lock()
	s.onStreamOpen, s.onStreamFrame, s.onStreamExit = onOpen, onFrame, onExit
	s.rank.mu.Unlock()
}

func (s *mockTPRankServer) CreateSession(ctx context.Context, req *pb.CreateSessionRequest) (*pb.CreateSessionResponse, error) {
	s.rank.mu.Lock()
	hook := s.onCreate
	s.rank.mu.Unlock()
	if hook != nil {
		if err := hook(ctx); err != nil {
			return nil, err
		}
	}
	s.rank.mu.Lock()
	defer s.rank.mu.Unlock()
	if err, ok := s.rank.failErr["CreateSession"]; ok {
		delete(s.rank.failErr, "CreateSession")
		return nil, err
	}
	s.createDev = req.GetDevice()
	if md, ok := metadata.FromIncomingContext(ctx); ok {
		if v := md.Get(tpRankMetadataKey); len(v) > 0 {
			s.tpRank = v[0]
		}
		if v := md.Get(tpWorldSizeMetadataKey); len(v) > 0 {
			s.tpWorldSize = v[0]
		}
	}
	return &pb.CreateSessionResponse{SessionId: s.rank.sid, Device: s.device, DeviceProperties: s.props}, nil
}

func (s *mockTPRankServer) PutTensor(c context.Context, r *pb.PutTensorRequest) (*pb.PutTensorResponse, error) {
	return s.rank.PutTensor(c, r)
}
func (s *mockTPRankServer) GetTensor(c context.Context, r *pb.GetTensorRequest) (*pb.GetTensorResponse, error) {
	return s.rank.GetTensor(c, r)
}
func (s *mockTPRankServer) RunOps(c context.Context, r *pb.RunOpsRequest) (*pb.RunOpsResponse, error) {
	return s.rank.RunOps(c, r)
}
func (s *mockTPRankServer) DefineFunction(c context.Context, r *pb.DefineFunctionRequest) (*pb.DefineFunctionResponse, error) {
	return s.rank.DefineFunction(c, r)
}
func (s *mockTPRankServer) CallFunction(c context.Context, r *pb.CallFunctionRequest) (*pb.CallFunctionResponse, error) {
	return s.rank.CallFunction(c, r)
}
func (s *mockTPRankServer) FreeTensors(c context.Context, r *pb.FreeTensorsRequest) (*pb.FreeTensorsResponse, error) {
	return s.rank.FreeTensors(c, r)
}
func (s *mockTPRankServer) GetSessionStats(c context.Context, r *pb.GetSessionStatsRequest) (*pb.GetSessionStatsResponse, error) {
	resp, err := s.rank.GetSessionStats(c, r)
	if err == nil && resp != nil && resp.GetDevice() == "" {
		resp = proto.CloneOf(resp)
		resp.Device = s.device
	}
	return resp, err
}
func (s *mockTPRankServer) CloseSession(c context.Context, r *pb.CloseSessionRequest) (*pb.CloseSessionResponse, error) {
	s.rank.mu.Lock()
	hook := s.onClose
	s.rank.mu.Unlock()
	if hook != nil {
		if err := hook(c); err != nil {
			return nil, err
		}
	}
	return s.rank.CloseSession(c, r)
}

func (s *mockTPRankServer) TensorStream(stream grpc.BidiStreamingServer[pb.StreamRequest, pb.StreamResponse]) error {
	s.rank.mu.Lock()
	onOpen, onFrame, onExit := s.onStreamOpen, s.onStreamFrame, s.onStreamExit
	s.rank.mu.Unlock()
	if onExit != nil {
		defer onExit()
	}
	sendErr := func(frame, reqID uint64, code codes.Code, msg string) error {
		return stream.Send(&pb.StreamResponse{Frame: &pb.StreamResponse_ErrorReply{
			ErrorReply: &pb.StreamErrorReply{RequestId: reqID, FrameIndex: frame, Code: int32(code), Message: msg},
		}})
	}
	first, err := stream.Recv()
	if errors.Is(err, io.EOF) {
		return nil
	}
	if err != nil {
		return err
	}
	if onOpen != nil {
		if err := onOpen(stream.Context()); err != nil {
			return err
		}
	}
	if sid := first.GetOpenStream().GetSessionId(); sid != s.rank.sid {
		return sendErr(0, 0, codes.NotFound, "unexpected session "+sid)
	}
	if err := stream.Send(&pb.StreamResponse{Frame: &pb.StreamResponse_StreamOpened{
		StreamOpened: &pb.StreamOpened{SessionId: s.rank.sid, Device: s.device},
	}}); err != nil {
		return err
	}
	freeLocked := func(hs []uint64) {
		for _, h := range hs {
			delete(s.rank.tensors, h)
			s.rank.freedT = append(s.rank.freedT, h)
		}
	}
	runOpLocked := func(op *pb.StreamRunOp) bool {
		freeLocked(op.GetFreeHandles())
		for _, a := range op.GetArgs() {
			if h := a.GetTensorHandle(); h != 0 {
				if _, ok := s.rank.tensors[h]; !ok {
					return false
				}
			}
		}
		for _, out := range op.GetOutputHandles() {
			s.rank.tensors[out] = []int64{4, 6}
		}
		return true
	}
	for frameIdx := uint64(1); ; frameIdx++ {
		req, err := stream.Recv()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		s.rank.mu.Lock()
		s.streamFrames = append(s.streamFrames, proto.CloneOf(req))
		s.rank.mu.Unlock()
		if onFrame != nil {
			if er := onFrame(stream.Context(), frameIdx, req); er != nil {
				return stream.Send(&pb.StreamResponse{Frame: &pb.StreamResponse_ErrorReply{ErrorReply: er}})
			}
		}
		s.rank.mu.Lock()
		var reply *pb.StreamResponse
		errCode, errReqID, errMsg := codes.OK, uint64(0), ""
		switch f := req.GetFrame().(type) {
		case *pb.StreamRequest_InternOp:
		case *pb.StreamRequest_PutTensor:
			s.rank.tensors[f.PutTensor.GetHandle()] = slices.Clone(f.PutTensor.GetShape())
		case *pb.StreamRequest_RunOp:
			if !runOpLocked(f.RunOp) {
				errCode, errMsg = codes.NotFound, "missing tensor handle"
			}
		case *pb.StreamRequest_RunOpsBatch:
			for _, op := range f.RunOpsBatch.GetOps() {
				if !runOpLocked(op) {
					errCode, errMsg = codes.NotFound, "missing tensor handle"
					break
				}
			}
			freeLocked(f.RunOpsBatch.GetFreeHandles())
		case *pb.StreamRequest_CallFunction:
			_, ok := s.rank.funcs[f.CallFunction.GetFunctionHandle()]
			for _, h := range f.CallFunction.GetInputHandles() {
				if _, exists := s.rank.tensors[h]; !exists {
					ok = false
				}
			}
			if !ok {
				errCode, errMsg = codes.NotFound, "missing function or input handle"
			} else {
				for _, out := range f.CallFunction.GetOutputHandles() {
					s.rank.tensors[out] = []int64{4, 6}
				}
				freeLocked(f.CallFunction.GetFreeHandles())
			}
		case *pb.StreamRequest_FreeHandles:
			freeLocked(f.FreeHandles.GetHandles())
		case *pb.StreamRequest_GetTensor:
			errReqID = f.GetTensor.GetRequestId()
			if shape, ok := s.rank.tensors[f.GetTensor.GetHandle()]; !ok {
				errCode, errMsg = codes.NotFound, "tensor not found"
			} else {
				reply = &pb.StreamResponse{Frame: &pb.StreamResponse_GetTensorReply{
					GetTensorReply: &pb.StreamGetTensorReply{
						RequestId: errReqID,
						Tensor:    &pb.TensorMeta{Handle: f.GetTensor.GetHandle(), Shape: slices.Clone(shape), Dtype: "float32"},
						Data:      []byte(s.rank.sid),
					},
				}}
			}
		case *pb.StreamRequest_Sync:
			s.rank.syncs++
			syncReply := &pb.StreamSyncReply{RequestId: f.Sync.GetRequestId()}
			if s.streamSyncSpecUpdates != nil {
				syncReply.SpeculationUpdates = s.streamSyncSpecUpdates(f.Sync.GetRequestId())
			}
			reply = &pb.StreamResponse{Frame: &pb.StreamResponse_SyncReply{SyncReply: syncReply}}
		}
		s.rank.mu.Unlock()
		if errCode != codes.OK {
			return sendErr(frameIdx, errReqID, errCode, errMsg)
		}
		if reply != nil {
			if err := stream.Send(reply); err != nil {
				return err
			}
		}
	}
}

func TestCreateSessionTP(t *testing.T) {
	for _, tc := range []struct {
		raw, wantBase string
		wantN         int
		wantTP        bool
		wantCode      codes.Code
	}{
		{"cuda:tp=2", "cuda", 2, true, codes.OK}, {"CUDA:TP=4", "cuda", 4, true, codes.OK},
		{"tpu:tp=2", "tpu", 2, true, codes.OK}, {"xla:tp=2", "xla", 2, true, codes.OK}, {"cpu:tp=2", "cpu", 2, true, codes.OK},
		{"cuda:tp=1", "", 0, true, codes.InvalidArgument}, {"cuda:tp=0", "", 0, true, codes.InvalidArgument},
		{"cuda:tp=-1", "", 0, true, codes.InvalidArgument}, {"cuda:tp=abc", "", 0, true, codes.InvalidArgument},
		{"cuda:tp=02", "", 0, true, codes.InvalidArgument}, {"bogus:tp=2", "", 0, true, codes.InvalidArgument},
		{"cuda", "", 0, false, codes.OK}, {"cuda:0", "", 0, false, codes.OK}, {"", "", 0, false, codes.OK},
	} {
		if base, n, isTP, err := parseTPDevice(tc.raw); base != tc.wantBase || n != tc.wantN || isTP != tc.wantTP || status.Code(err) != tc.wantCode {
			t.Errorf("parseTPDevice(%q) = (%q,%d,%v,%v), want (%q,%d,%v,%v)", tc.raw, base, n, isTP, status.Code(err), tc.wantBase, tc.wantN, tc.wantTP, tc.wantCode)
		}
	}

	ctx := t.Context()
	r0 := &mockTPRankServer{rank: newMockTPRank("r0-sid", 100), device: "cuda:0", props: &pb.DeviceProperties{Name: "NVIDIA H100", Major: 9}}
	r1 := &mockTPRankServer{rank: newMockTPRank("r1-sid", 200), device: "cuda:0", props: &pb.DeviceProperties{Name: "NVIDIA L4", Major: 8}}
	addr0, addr1 := startFakeWorkerServer(t, r0), startFakeWorkerServer(t, r1)
	r0Returned := make(chan struct{})
	conn0, err := grpc.NewClient(addr0,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithUnaryInterceptor(func(c context.Context, m string, req, reply any, cc *grpc.ClientConn, inv grpc.UnaryInvoker, opts ...grpc.CallOption) error {
			err := inv(c, m, req, reply, cc, opts...)
			if m == pb.TensorWorker_CreateSession_FullMethodName && err == nil {
				select {
				case <-r0Returned:
				default:
					close(r0Returned)
				}
			}
			return err
		}),
	)
	if err != nil {
		t.Fatalf("grpc.NewClient(addr0): %v", err)
	}
	t.Cleanup(func() { _ = conn0.Close() })
	srv := NewServer(nil, "", "", "")
	srv.conns = map[string]*grpc.ClientConn{addr0: conn0}
	srv.UseExternalExecutors(ctx, []string{addr0, addr1})
	client := startRouterGRPC(t, srv)

	if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:tp=1"}); status.Code(err) != codes.InvalidArgument {
		t.Fatalf("cuda:tp=1 code=%v, want InvalidArgument", status.Code(err))
	}
	if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:tp=3"}); status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("cuda:tp=3 code=%v, want FailedPrecondition", status.Code(err))
	}
	if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:tp=9223372036854775807"}); status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("huge world_size code=%v, want FailedPrecondition", status.Code(err))
	}
	blockUntilCancel := func(c context.Context) error { <-c.Done(); return c.Err() }
	// Default createWorkerTimeout bounds hung ranks when caller ctx has no deadline.
	srv.workerCreateTimeout = 50 * time.Millisecond
	r0.setOnCreate(blockUntilCancel)
	r1.setOnCreate(blockUntilCancel)
	if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:tp=2"}); status.Code(err) != codes.DeadlineExceeded {
		t.Fatalf("hung CreateSession err=%v, want DeadlineExceeded", err)
	}
	srv.workerCreateTimeout = 0
	// First rank failure cancels hung sibling ranks instead of blocking.
	r1.setOnCreate(nil)
	r1.rank.failErr["CreateSession"] = status.Error(codes.Unavailable, "rank1 down")
	if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:tp=2"}); status.Code(err) != codes.Unavailable || !strings.Contains(err.Error(), "tp rank 1") {
		t.Fatalf("hung-sibling CreateSession err=%v, want Unavailable from tp rank 1", err)
	}
	// Partial failure rolls back already-opened rank sessions and registers nothing.
	r0.setOnCreate(nil)
	r1.setOnCreate(func(context.Context) error {
		<-r0Returned
		return status.Error(codes.Unavailable, "rank1 late fail")
	})
	if _, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:tp=2"}); status.Code(err) != codes.Unavailable || !strings.Contains(err.Error(), "tp rank 1") {
		t.Fatalf("partial CreateSession err=%v, want Unavailable from tp rank 1", err)
	}
	if !r0.rank.closed || len(srv.tpSessions.Snapshot()) != 0 {
		t.Fatalf("partial failure did not roll back: r0.closed=%v tpSessions=%d", r0.rank.closed, len(srv.tpSessions.Snapshot()))
	}
	r0.rank.closed = false
	r1.setOnCreate(nil)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:tp=2"})
	if err != nil {
		t.Fatalf("CreateSession(cuda:tp=2): %v", err)
	}
	sid := sess.GetSessionId()
	if sid == "" || sess.GetDevice() != "cuda:0" || sess.GetDeviceProperties().GetName() != "NVIDIA H100" {
		t.Fatalf("unexpected CreateSessionResponse: %+v", sess)
	}
	if r0.createDev != "cuda" || r1.createDev != "cuda" || r0.tpRank != "0" || r1.tpRank != "1" || r0.tpWorldSize != "2" || r1.tpWorldSize != "2" {
		t.Fatalf("unexpected rank metadata: r0=(%q,%q,%q) r1=(%q,%q,%q)", r0.createDev, r0.tpRank, r0.tpWorldSize, r1.createDev, r1.tpRank, r1.tpWorldSize)
	}
	put := func(shape ...int64) uint64 {
		resp, err := client.PutTensor(ctx, &pb.PutTensorRequest{SessionId: sid, Shape: shape, Dtype: "float32"})
		if err != nil {
			t.Fatalf("PutTensor(%v): %v", shape, err)
		}
		return resp.GetTensor().GetHandle()
	}
	hX, hWU, hWD, hBD := put(4, 6), put(8, 6), put(6, 8), put(6)
	defReq := testTPMLPGraph(t, []uint64{hWU, hWD, hBD})
	defReq.SessionId = sid
	defResp, err := client.DefineFunction(ctx, defReq)
	if err != nil || len(r0.rank.sliceOps) != 4 || len(r1.rank.sliceOps) != 4 {
		t.Fatalf("DefineFunction err=%v slices=(%d,%d)", err, len(r0.rank.sliceOps), len(r1.rank.sliceOps))
	}
	if _, err := client.CallFunction(ctx, &pb.CallFunctionRequest{SessionId: sid, Handle: defResp.GetHandle(), InputHandles: []uint64{hX}}); err != nil {
		t.Fatalf("CallFunction: %v", err)
	}
	statsResp, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid})
	if err != nil {
		t.Fatalf("GetSessionStats: %v", err)
	}
	if statsResp.GetSessionId() != sid || statsResp.GetDevice() != "cuda:0" || len(statsResp.GetFunctions()) != 1 || statsResp.GetFunctions()[0].GetHandle() != defResp.GetHandle() {
		t.Fatalf("unexpected GetSessionStatsResponse: %+v", statsResp)
	}
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid}); err != nil {
		t.Fatalf("CloseSession: %v", err)
	}
	if !r0.rank.closed || !r1.rank.closed || len(srv.tpSessions.Snapshot()) != 0 {
		t.Fatalf("CloseSession did not clean up: r0.closed=%v r1.closed=%v tpSessions=%d", r0.rank.closed, r1.rank.closed, len(srv.tpSessions.Snapshot()))
	}
	if _, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid}); status.Code(err) != codes.NotFound {
		t.Fatalf("GetSessionStats after CloseSession err=%v, want NotFound", err)
	}

	// Partial CloseSession failure still closes healthy siblings and removes the group.
	r0.rank.closed, r1.rank.closed = false, false
	sess2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:tp=2"})
	if err != nil {
		t.Fatalf("second CreateSession(cuda:tp=2): %v", err)
	}
	r1CloseFailed := make(chan struct{})
	r1.setOnClose(func(context.Context) error {
		close(r1CloseFailed)
		return status.Error(codes.Unavailable, "rank1 disconnected")
	})
	r0.setOnClose(func(c context.Context) error { <-r1CloseFailed; return c.Err() })
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sess2.GetSessionId()}); status.Code(err) != codes.Unavailable || !strings.Contains(err.Error(), "tp rank 1") {
		t.Fatalf("partial CloseSession err=%v, want Unavailable from tp rank 1", err)
	}
	if !r0.rank.closed || len(srv.tpSessions.Snapshot()) != 0 {
		t.Fatalf("partial CloseSession leaked: r0.closed=%v tpSessions=%d", r0.rank.closed, len(srv.tpSessions.Snapshot()))
	}
}

func TestTPSessionGroup_PostTPDeviceFusionAndShardingLogs(t *testing.T) {
	const tpSwiGLURMSNormDSL = `%x: f32[4, 6]
		%res: f32[4, 6]
		bound %wg: f32[8, 6]
		bound %wu: f32[8, 6]
		bound %wd: f32[6, 8]
		bound %rw: f32[6]
		%wgt: f32[6, 8] = aten.t.default(%wg)
		%gate: f32[4, 8] = aten.mm.default(%x, %wgt)
		%wut: f32[6, 8] = aten.t.default(%wu)
		%up: f32[4, 8] = aten.mm.default(%x, %wut)
		%act: f32[4, 8] = aten.silu.default(%gate)
		%mul: f32[4, 8] = aten.mul.Tensor(%act, %up)
		%wdt: f32[8, 6] = aten.t.default(%wd)
		%down: f32[4, 6] = aten.mm.default(%mul, %wdt)
		%sum: f32[4, 6] = aten.add.Tensor(%down, %res)
		%norm: f32[4, 6] = aten.rms_norm.default(%sum, [6], %rw, 1e-6)
		return %norm, %sum`

	var logBuf bytes.Buffer
	ctx := klog.NewContext(t.Context(), textlogger.NewLogger(textlogger.NewConfig(textlogger.Output(&logBuf), textlogger.Verbosity(1))))
	newGroup := func(sid, dev string) (*TPSessionGroup, [2]*mockTPRank) {
		r0, r1 := newMockTPRank(sid+"-0", 10), newMockTPRank(sid+"-1", 200)
		g, err := NewTPSessionGroup(sid, []TPRankSession{{Client: r0, SessionID: r0.sid}, {Client: r1, SessionID: r1.sid}}, dev, false)
		if err != nil {
			t.Fatalf("NewTPSessionGroup(%s): %v", sid, err)
		}
		return g, [2]*mockTPRank{r0, r1}
	}
	put := func(g *TPSessionGroup, shape ...int64) uint64 {
		resp, err := g.PutTensor(ctx, &pb.PutTensorRequest{Shape: shape, Dtype: "float32"})
		if err != nil {
			t.Fatalf("PutTensor(%v): %v", shape, err)
		}
		return resp.GetTensor().GetHandle()
	}

	group, ranks := newGroup("tp-cuda", "cuda:0")
	if group.Device() != "cuda:0" {
		t.Fatalf("Device() = %q, want cuda:0", group.Device())
	}
	hWG, hWU, hWD, hRW := put(group, 8, 6), put(group, 8, 6), put(group, 6, 8), put(group, 6)
	req := parseATenGraph(t, tpSwiGLURMSNormDSL)
	req.Name, req.BoundInputHandles = "swiglu_norm", []uint64{hWG, hWU, hWD, hRW}
	defResp, err := group.DefineFunction(ctx, req)
	if err != nil {
		t.Fatalf("DefineFunction(cuda sharded): %v", err)
	}
	for r, m := range ranks {
		defined := m.funcs[group.functions[defResp.GetHandle()].rankHandles[r]]
		ops := opNamesOf(defined)
		arIdx, normIdx := slices.Index(ops, TPAllReduceSumOp), slices.Index(ops, fusedAddRMSNormWorkerOp)
		if arIdx < 0 || normIdx < 0 || arIdx >= normIdx || !slices.Contains(ops, "aten.split_with_sizes.default") || slices.Contains(ops, "aten.rms_norm.default") {
			t.Fatalf("rank %d: unexpected fused ops %v", r, ops)
		}
		for i, want := range [][]int64{{4, 6}, {4, 6}, {6, 4}, {6}} {
			if got := m.tensors[defined.GetBoundInputHandles()[i]]; !slices.Equal(got, want) {
				t.Fatalf("rank %d bound[%d] shape = %v, want %v", r, i, got, want)
			}
		}
	}
	for _, want := range []string{`sharded_blocks=1`, `world_size=2`, `replicated=false`, `reason=""`, `Fused TP DefineFunction op graph`} {
		if !strings.Contains(logBuf.String(), want) {
			t.Fatalf("sharded log missing %s:\n%s", want, logBuf.String())
		}
	}

	// Replicated fallback still runs per-rank device fusion rewrites and logs the fallback reason.
	logBuf.Reset()
	fallbackReq := parseATenGraph(t, `%x: f32[4, 6]
		%res: f32[4, 6]
		bound %rw: f32[6]
		%sum: f32[4, 6] = aten.add.Tensor(%x, %res)
		%norm: f32[4, 6] = aten.rms_norm.default(%sum, [6], %rw, 1e-6)
		return %norm, %sum`)
	fallbackReq.Name, fallbackReq.BoundInputHandles = "norm_only", []uint64{hRW}
	fbResp, err := group.DefineFunction(ctx, fallbackReq)
	if err != nil {
		t.Fatalf("DefineFunction(cuda fallback): %v", err)
	}
	for r, m := range ranks {
		if ops := opNamesOf(m.funcs[group.functions[fbResp.GetHandle()].rankHandles[r]]); !slices.Contains(ops, fusedAddRMSNormWorkerOp) || slices.Contains(ops, TPAllReduceSumOp) {
			t.Fatalf("rank %d fallback ops = %v, want %s without all-reduce", r, ops, fusedAddRMSNormWorkerOp)
		}
	}
	for _, want := range []string{`sharded_blocks=0`, `world_size=2`, `replicated=true`, `no shardable Megatron TP blocks found`} {
		if !strings.Contains(logBuf.String(), want) {
			t.Fatalf("fallback log missing %s:\n%s", want, logBuf.String())
		}
	}

	// A CPU TP group shards weights and emits all-reduce without CUDA-only fusions.
	cpuGroup, cpuRanks := newGroup("tp-cpu", "cpu")
	cpuReq := parseATenGraph(t, tpSwiGLURMSNormDSL)
	cpuReq.BoundInputHandles = []uint64{put(cpuGroup, 8, 6), put(cpuGroup, 8, 6), put(cpuGroup, 6, 8), put(cpuGroup, 6)}
	cpuResp, err := cpuGroup.DefineFunction(ctx, cpuReq)
	if err != nil {
		t.Fatalf("DefineFunction(cpu): %v", err)
	}
	for r, m := range cpuRanks {
		if ops := opNamesOf(m.funcs[cpuGroup.functions[cpuResp.GetHandle()].rankHandles[r]]); !slices.Contains(ops, TPAllReduceSumOp) || slices.Contains(ops, fusedAddRMSNormWorkerOp) || slices.Contains(ops, "aten.split_with_sizes.default") {
			t.Fatalf("cpu rank %d ops = %v, want TP all-reduce without CUDA fusions", r, ops)
		}
	}
}

func TestTPSessionGroup_TensorStream(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()

	r0 := &mockTPRankServer{rank: newMockTPRank("r0-stream", 10), device: "cuda:0"}
	r1 := &mockTPRankServer{rank: newMockTPRank("r1-stream", 200), device: "cuda:1"}
	addr0, addr1 := startFakeWorkerServer(t, r0), startFakeWorkerServer(t, r1)
	srv := NewServer(nil, "", "", "")
	srv.UseExternalExecutors(ctx, []string{addr0, addr1})
	client := startRouterGRPC(t, srv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:tp=2"})
	if err != nil {
		t.Fatalf("CreateSession(cuda:tp=2): %v", err)
	}
	sid := sess.GetSessionId()

	// Seed server-allocated tensors (r0: 11..15, r1: 201..205) and a sharded function.
	put := func(shape ...int64) uint64 {
		t.Helper()
		resp, err := client.PutTensor(ctx, &pb.PutTensorRequest{SessionId: sid, Shape: shape, Dtype: "float32"})
		if err != nil {
			t.Fatalf("PutTensor(%v): %v", shape, err)
		}
		return resp.GetTensor().GetHandle()
	}
	hX, hKeep, hWU, hWD, hBD := put(4, 6), put(4, 6), put(8, 6), put(6, 8), put(6)
	defReq := testTPMLPGraph(t, []uint64{hWU, hWD, hBD})
	defReq.SessionId = sid
	defResp, err := client.DefineFunction(ctx, defReq)
	if err != nil {
		t.Fatalf("DefineFunction: %v", err)
	}

	openStream := func(t *testing.T, sessionID string) pb.TensorWorker_TensorStreamClient {
		t.Helper()
		st, err := client.TensorStream(ctx)
		if err != nil {
			t.Fatalf("TensorStream(%q): %v", sessionID, err)
		}
		if err := st.Send(&pb.StreamRequest{
			Frame: &pb.StreamRequest_OpenStream{OpenStream: &pb.StreamOpen{SessionId: sessionID}},
		}); err != nil {
			t.Fatalf("Send(OpenStream %q): %v", sessionID, err)
		}
		return st
	}

	t.Run("PipelinedFanOutAndHandleRemapping", func(t *testing.T) {
		st := openStream(t, sid)
		openedResp, err := st.Recv()
		if err != nil || openedResp.GetStreamOpened().GetSessionId() != sid || openedResp.GetStreamOpened().GetDevice() != "cuda:0" {
			t.Fatalf("StreamOpened = (%v, %v), want session=%q device=cuda:0", openedResp, err, sid)
		}
		const (
			hClientIn = tpClientHandleMin + 1
			hOpOut    = tpClientHandleMin + 2
			hBatchOut = tpClientHandleMin + 3
			hFnOut    = tpClientHandleMin + 4
		)
		for _, f := range []*pb.StreamRequest{
			{Frame: &pb.StreamRequest_InternOp{InternOp: &pb.StreamInternOp{OpId: 1, OpName: "aten.add.Tensor"}}},
			{Frame: &pb.StreamRequest_PutTensor{PutTensor: &pb.StreamPutTensor{Handle: hClientIn, Shape: []int64{4, 6}, Dtype: "float32"}}},
			{Frame: &pb.StreamRequest_RunOp{RunOp: &pb.StreamRunOp{
				Target:        &pb.StreamRunOp_OpId{OpId: 1},
				Args:          []*pb.OpArg{{Kind: &pb.OpArg_TensorHandle{TensorHandle: hX}}, {Kind: &pb.OpArg_TensorHandle{TensorHandle: hClientIn}}},
				OutputHandles: []uint64{hOpOut},
			}}},
			{Frame: &pb.StreamRequest_RunOpsBatch{RunOpsBatch: &pb.StreamRunOpsBatch{
				Ops: []*pb.StreamRunOp{{
					Target:        &pb.StreamRunOp_Op{Op: "aten.relu.default"},
					Args:          []*pb.OpArg{{Kind: &pb.OpArg_TensorHandle{TensorHandle: hOpOut}}},
					OutputHandles: []uint64{hBatchOut},
				}},
			}}},
			{Frame: &pb.StreamRequest_CallFunction{CallFunction: &pb.StreamCallFunction{
				FunctionHandle: defResp.GetHandle(),
				InputHandles:   []uint64{hBatchOut},
				OutputHandles:  []uint64{hFnOut},
				FreeHandles:    []uint64{hOpOut},
			}}},
			// Include unknown server handle 202 (live on rank 1 as hKeep) to verify handle isolation.
			{Frame: &pb.StreamRequest_FreeHandles{FreeHandles: &pb.StreamFreeHandles{Handles: []uint64{hClientIn, 202}}}},
			{Frame: &pb.StreamRequest_GetTensor{GetTensor: &pb.StreamGetTensor{RequestId: 41, Handle: hFnOut}}},
			{Frame: &pb.StreamRequest_Sync{Sync: &pb.StreamSync{RequestId: 42, Wait: proto.Bool(true)}}},
		} {
			if err := st.Send(f); err != nil {
				t.Fatalf("Send(%T): %v", f.GetFrame(), err)
			}
		}
		if err := st.CloseSend(); err != nil {
			t.Fatalf("CloseSend: %v", err)
		}
		getResp, err := st.Recv()
		if err != nil || getResp.GetGetTensorReply().GetRequestId() != 41 || string(getResp.GetGetTensorReply().GetData()) != "r0-stream" {
			t.Fatalf("GetTensorReply = (%v, %v), want req_id=41 data=r0-stream", getResp, err)
		}
		syncResp, err := st.Recv()
		if err != nil || syncResp.GetSyncReply().GetRequestId() != 42 {
			t.Fatalf("SyncReply = (%v, %v), want req_id=42", syncResp, err)
		}
		if _, err := st.Recv(); !errors.Is(err, io.EOF) {
			t.Fatalf("trailing Recv err = %v, want EOF", err)
		}
		if got0, got1 := r0.streamFrames[2].GetRunOp().GetArgs()[0].GetTensorHandle(), r1.streamFrames[2].GetRunOp().GetArgs()[0].GetTensorHandle(); got0 != 11 || got1 != 201 {
			t.Fatalf("RunOp remapped input handles = (%d, %d), want (11, 201)", got0, got1)
		}
		if fn0, fn1 := r0.streamFrames[4].GetCallFunction().GetFunctionHandle(), r1.streamFrames[4].GetCallFunction().GetFunctionHandle(); fn0 != 11 || fn1 != 201 {
			t.Fatalf("CallFunction remapped handles = (%d, %d), want (11, 201)", fn0, fn1)
		}
		if r1.streamFrames[6].GetSync().GetRequestId() != 41 || r0.rank.syncs != 1 || r1.rank.syncs != 2 {
			t.Fatalf("barrier mismatch: r1 frame6=%v syncs=(%d,%d)", r1.streamFrames[6], r0.rank.syncs, r1.rank.syncs)
		}
		if _, ok := r1.rank.tensors[202]; !ok {
			t.Fatalf("unknown server handle 202 in FreeHandles deleted live rank-1 tensor for %d", hKeep)
		}
	})

	t.Run("DeferredHandleDrops", func(t *testing.T) {
		hConfirmed, hUnconfirmed, hEOFDrop := put(4, 6), put(4, 6), put(4, 6)
		failCall := func(_ context.Context, idx uint64, req *pb.StreamRequest) *pb.StreamErrorReply {
			if req.GetCallFunction() != nil {
				return &pb.StreamErrorReply{FrameIndex: idx, Code: int32(codes.FailedPrecondition), Message: "call failed"}
			}
			return nil
		}
		r0.setStreamHooks(nil, failCall, nil)
		r1.setStreamHooks(nil, failCall, nil)
		t.Cleanup(func() {
			r0.setStreamHooks(nil, nil, nil)
			r1.setStreamHooks(nil, nil, nil)
		})

		st := openStream(t, sid)
		if _, err := st.Recv(); err != nil {
			t.Fatalf("StreamOpened: %v", err)
		}
		for _, f := range []*pb.StreamRequest{
			{Frame: &pb.StreamRequest_FreeHandles{FreeHandles: &pb.StreamFreeHandles{Handles: []uint64{hConfirmed}}}},
			{Frame: &pb.StreamRequest_Sync{Sync: &pb.StreamSync{RequestId: 51}}},
			{Frame: &pb.StreamRequest_CallFunction{CallFunction: &pb.StreamCallFunction{
				FunctionHandle: defResp.GetHandle(),
				InputHandles:   []uint64{hX},
				OutputHandles:  []uint64{tpClientHandleMin + 99},
				FreeHandles:    []uint64{hUnconfirmed},
			}}},
			{Frame: &pb.StreamRequest_Sync{Sync: &pb.StreamSync{RequestId: 52}}},
		} {
			if err := st.Send(f); err != nil {
				t.Fatalf("Send(%T): %v", f.GetFrame(), err)
			}
		}
		if resp, err := st.Recv(); err != nil || resp.GetSyncReply().GetRequestId() != 51 {
			t.Fatalf("first barrier = (%v, %v), want SyncReply(51)", resp, err)
		}
		if resp, err := st.Recv(); err != nil || codes.Code(resp.GetErrorReply().GetCode()) != codes.FailedPrecondition || resp.GetErrorReply().GetFrameIndex() != 3 {
			t.Fatalf("failed call reply = (%v, %v), want FailedPrecondition at frame 3", resp, err)
		}
		if _, err := st.Recv(); !errors.Is(err, io.EOF) {
			t.Fatalf("trailing Recv err = %v, want EOF", err)
		}
		r0.setStreamHooks(nil, nil, nil)
		r1.setStreamHooks(nil, nil, nil)

		if _, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: hConfirmed}); status.Code(err) != codes.NotFound {
			t.Fatalf("GetTensor(hConfirmed) err = %v, want NotFound", err)
		}
		if _, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: hUnconfirmed}); err != nil {
			t.Fatalf("GetTensor(hUnconfirmed) after failed stream err = %v, want nil", err)
		}
		// Verify hUnconfirmed remains usable on a new TensorStream and clean EOF commits pending drops.
		st2 := openStream(t, sid)
		if _, err := st2.Recv(); err != nil {
			t.Fatalf("st2 StreamOpened: %v", err)
		}
		if err := st2.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_GetTensor{
			GetTensor: &pb.StreamGetTensor{RequestId: 53, Handle: hUnconfirmed},
		}}); err != nil {
			t.Fatalf("Send(GetTensor hUnconfirmed): %v", err)
		}
		if err := st2.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_FreeHandles{
			FreeHandles: &pb.StreamFreeHandles{Handles: []uint64{hEOFDrop}},
		}}); err != nil {
			t.Fatalf("Send(FreeHandles hEOFDrop): %v", err)
		}
		if err := st2.CloseSend(); err != nil {
			t.Fatalf("st2 CloseSend: %v", err)
		}
		if resp, err := st2.Recv(); err != nil || resp.GetGetTensorReply().GetRequestId() != 53 {
			t.Fatalf("st2 GetTensor(hUnconfirmed) = (%v, %v), want req_id=53", resp, err)
		}
		if _, err := st2.Recv(); !errors.Is(err, io.EOF) {
			t.Fatalf("st2 trailing Recv err = %v, want EOF", err)
		}
		if _, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: hEOFDrop}); status.Code(err) != codes.NotFound {
			t.Fatalf("GetTensor(hEOFDrop after clean EOF) err = %v, want NotFound", err)
		}
	})

	t.Run("OpenRollback", func(t *testing.T) {
		r0Opened, r0Exited := make(chan struct{}), make(chan struct{})
		r0.setStreamHooks(func(context.Context) error { close(r0Opened); return nil }, nil, func() { close(r0Exited) })
		r1.setStreamHooks(func(context.Context) error { <-r0Opened; return status.Error(codes.Unavailable, "rank1 down") }, nil, nil)
		t.Cleanup(func() {
			r0.setStreamHooks(nil, nil, nil)
			r1.setStreamHooks(nil, nil, nil)
		})
		failOpen := openStream(t, sid)
		if _, err := failOpen.Recv(); status.Code(err) != codes.Unavailable || !strings.Contains(err.Error(), "tp rank 1") {
			t.Fatalf("open rollback err = %v, want Unavailable from tp rank 1", err)
		}
		<-r0Exited
	})

	t.Run("RankErrorCancelsHungSibling", func(t *testing.T) {
		r0ErrExited := make(chan struct{})
		r0.setStreamHooks(nil, func(c context.Context, _ uint64, req *pb.StreamRequest) *pb.StreamErrorReply {
			if req.GetSync() != nil {
				<-c.Done()
			}
			return nil
		}, func() { close(r0ErrExited) })
		r1.setStreamHooks(nil, func(_ context.Context, idx uint64, req *pb.StreamRequest) *pb.StreamErrorReply {
			if req.GetRunOp() != nil {
				return &pb.StreamErrorReply{FrameIndex: idx, Code: int32(codes.Internal), Message: "rank1 boom"}
			}
			return nil
		}, nil)
		t.Cleanup(func() {
			r0.setStreamHooks(nil, nil, nil)
			r1.setStreamHooks(nil, nil, nil)
		})
		errStream := openStream(t, sid)
		if _, err := errStream.Recv(); err != nil {
			t.Fatalf("errStream StreamOpened: %v", err)
		}
		_ = errStream.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_RunOp{RunOp: &pb.StreamRunOp{
			Target: &pb.StreamRunOp_Op{Op: "aten.zeros.default"},
		}}})
		_ = errStream.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_Sync{Sync: &pb.StreamSync{RequestId: 99}}})
		errResp, err := errStream.Recv()
		er := errResp.GetErrorReply()
		if err != nil || er == nil || er.GetFrameIndex() != 1 || codes.Code(er.GetCode()) != codes.Internal || !strings.Contains(er.GetMessage(), "tp rank 1: rank1 boom") {
			t.Fatalf("rank error reply = (%v, %v), want Internal frame 1 from tp rank 1", errResp, err)
		}
		if _, err := errStream.Recv(); !errors.Is(err, io.EOF) {
			t.Fatalf("rank error trailing Recv err = %v, want EOF", err)
		}
		<-r0ErrExited
	})

	t.Run("RouterHandleLookupError", func(t *testing.T) {
		badSt := openStream(t, sid)
		if _, err := badSt.Recv(); err != nil {
			t.Fatalf("badSt StreamOpened: %v", err)
		}
		_ = badSt.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_GetTensor{GetTensor: &pb.StreamGetTensor{RequestId: 77, Handle: 202}}})
		badResp, err := badSt.Recv()
		if er := badResp.GetErrorReply(); err != nil || er == nil || codes.Code(er.GetCode()) != codes.NotFound || er.GetFrameIndex() != 1 || er.GetRequestId() != 77 {
			t.Fatalf("unknown handle GetTensor = (%v, %v), want NotFound frame 1 req_id 77", badResp, err)
		}
		if _, err := badSt.Recv(); !errors.Is(err, io.EOF) {
			t.Fatalf("badSt trailing Recv err = %v, want EOF", err)
		}
	})

	t.Run("ClosedSessions", func(t *testing.T) {
		const colonSID = "tp:stream-closed"
		closedDirectly, err := NewTPSessionGroup(colonSID, []TPRankSession{
			{Client: newMockTPRank("c0", 10), SessionID: "c0"},
			{Client: newMockTPRank("c1", 200), SessionID: "c1"},
		}, "", false)
		if err != nil || srv.RegisterTPSession(closedDirectly) != nil {
			t.Fatalf("register colon TP session: %v", err)
		}
		if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid}); err != nil {
			t.Fatalf("CloseSession: %v", err)
		}
		if _, err := closedDirectly.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: colonSID}); err != nil {
			t.Fatalf("closedDirectly.CloseSession: %v", err)
		}
		for _, id := range []string{sid, colonSID} {
			closedSt := openStream(t, id)
			resp, err := closedSt.Recv()
			if err != nil || codes.Code(resp.GetErrorReply().GetCode()) != codes.NotFound || resp.GetErrorReply().GetFrameIndex() != 0 {
				t.Fatalf("TensorStream(%q after close) = (%v, %v), want NotFound at frame 0", id, resp, err)
			}
			if _, err := closedSt.Recv(); !errors.Is(err, io.EOF) {
				t.Fatalf("TensorStream(%q after close) trailing Recv err = %v, want EOF", id, err)
			}
		}
	})
}

func TestTPSessionGroup_MoEIndexedMatvecSlicingAndFusion(t *testing.T) {
	ctx := t.Context()
	newGroup := func(sid, dev string) (*TPSessionGroup, [2]*mockTPRank) {
		r0, r1 := newMockTPRank(sid+"-0", 10), newMockTPRank(sid+"-1", 200)
		g, err := NewTPSessionGroup(sid, []TPRankSession{{Client: r0, SessionID: r0.sid}, {Client: r1, SessionID: r1.sid}}, dev, true)
		if err != nil {
			t.Fatalf("NewTPSessionGroup(%s): %v", sid, err)
		}
		return g, [2]*mockTPRank{r0, r1}
	}
	putDtype := func(g *TPSessionGroup, dtype string, shape ...int64) uint64 {
		resp, err := g.PutTensor(ctx, &pb.PutTensorRequest{Shape: shape, Dtype: dtype})
		if err != nil {
			t.Fatalf("PutTensor(%s, %v): %v", dtype, shape, err)
		}
		return resp.GetTensor().GetHandle()
	}
	put := func(g *TPSessionGroup, shape ...int64) uint64 { return putDtype(g, "bfloat16", shape...) }

	t.Run("fp4_paired_half_slicing_and_leak_free_cleanup", func(t *testing.T) {
		g, ranks := newGroup("tp-moe-fp4", "cuda:0")
		bound := []uint64{
			putDtype(g, "int8", 4, 256, 32), putDtype(g, float8E8M0Dtype, 4, 256, 2),
			putDtype(g, "int8", 4, 64, 64), putDtype(g, float8E8M0Dtype, 4, 64, 4),
		}
		req := parseATenGraph(t, testTPMoEFP4DSL)
		req.BoundInputHandles = bound

		defResp, err := g.DefineFunction(ctx, req)
		if err != nil {
			t.Fatalf("DefineFunction(fp4 moe): %v", err)
		}
		wantNarrowStarts := [2][]int64{
			{0, 128, 0, 128, 0, 0},
			{64, 192, 64, 192, 32, 2},
		}
		wantShapes := [][]int64{{4, 128, 32}, {4, 128, 2}, {4, 64, 32}, {4, 64, 2}}
		wantDtypes := []string{"int8", float8E8M0Dtype, "int8", float8E8M0Dtype}
		for r, m := range ranks {
			// 4 original uploaded weights + 4 final sharded weights = 8 live tensors.
			if len(m.tensors) != 8 {
				t.Fatalf("rank %d live tensors = %d, want 8 (no leaked temp handles)", r, len(m.tensors))
			}
			if len(m.sliceOps) != 13 {
				t.Fatalf("rank %d sliceOps = %d, want 6 narrow + 2 view(uint8) + 2 cat + 2 clone + 1 view(e8m0)", r, len(m.sliceOps))
			}
			for j, wantStart := range wantNarrowStarts[r] {
				op := m.sliceOps[j]
				if op.GetOp() != "aten.narrow.default" || op.GetArgs()[2].GetIntVal() != wantStart {
					t.Fatalf("rank %d narrow[%d] = %s start=%d, want start=%d", r, j, op.GetOp(), op.GetArgs()[2].GetIntVal(), wantStart)
				}
			}
			for j := 6; j < 8; j++ {
				op := m.sliceOps[j]
				if op.GetOp() != "aten.view.dtype" || op.GetArgs()[0].GetTensorHandle() != m.sliceOut[j-4] || op.GetArgs()[1].GetDtypeVal() != "uint8" {
					t.Fatalf("rank %d view_u8[%d] = %v, want aten.view.dtype(%d, uint8)", r, j, op, m.sliceOut[j-4])
				}
			}
			wantCatInputs := [][2]uint64{{m.sliceOut[0], m.sliceOut[1]}, {m.sliceOut[6], m.sliceOut[7]}}
			for j := range 2 {
				op := m.sliceOps[8+j]
				items := op.GetArgs()[0].GetSequenceVal().GetItems()
				if op.GetOp() != "aten.cat.default" || op.GetArgs()[1].GetIntVal() != 1 || len(items) != 2 ||
					items[0].GetTensorHandle() != wantCatInputs[j][0] || items[1].GetTensorHandle() != wantCatInputs[j][1] {
					t.Fatalf("rank %d cat[%d] = %v, want aten.cat.default(%v, dim=1)", r, j, op, wantCatInputs[j])
				}
			}
			for j := 10; j < 12; j++ {
				if op := m.sliceOps[j]; !isContiguousCloneOp(op) {
					t.Fatalf("rank %d clone[%d] = %v, want aten.clone.default(..., memory_format=contiguous_format)", r, j, op)
				}
			}
			if op := m.sliceOps[12]; op.GetOp() != "aten.view.dtype" || op.GetArgs()[0].GetTensorHandle() != m.sliceOut[9] || op.GetArgs()[1].GetDtypeVal() != float8E8M0Dtype {
				t.Fatalf("rank %d view_e8m0 = %v, want aten.view.dtype(%d, %s)", r, op, m.sliceOut[9], float8E8M0Dtype)
			}
			for _, tmpIdx := range []int{0, 1, 2, 3, 4, 5, 6, 7, 9} {
				if _, alive := m.tensors[m.sliceOut[tmpIdx]]; alive {
					t.Fatalf("rank %d temp handle sliceOut[%d]=%d leaked", r, tmpIdx, m.sliceOut[tmpIdx])
				}
			}
			defined := m.funcs[g.functions[defResp.GetHandle()].rankHandles[r]]
			for i, want := range wantShapes {
				bh := defined.GetBoundInputHandles()[i]
				if got := m.tensors[bh]; !slices.Equal(got, want) || m.dtypes[bh] != wantDtypes[i] {
					t.Fatalf("rank %d bound[%d] = (%v, %q), want (%v, %q)", r, i, got, m.dtypes[bh], want, wantDtypes[i])
				}
			}
		}

		if _, err := g.FreeFunctions(ctx, &pb.FreeFunctionsRequest{Handles: []uint64{defResp.GetHandle()}}); err != nil {
			t.Fatalf("FreeFunctions: %v", err)
		}
		for r, m := range ranks {
			if len(m.tensors) != 4 {
				t.Fatalf("rank %d live tensors after FreeFunctions = %d, want 4 originals", r, len(m.tensors))
			}
		}
	})

	t.Run("split_halves_failure_rolls_back_all_narrow_and_temp_handles", func(t *testing.T) {
		for _, tc := range []struct{ name, failKey, errMsg string }{
			{"view_uint8", "RunOps:view:uint8", "view u8 oom"},
			{"cat", "RunOps:cat", "cat oom"},
			{"view_e8m0", "RunOps:view:" + float8E8M0Dtype, "view e8m0 oom"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				g, ranks := newGroup("tp-moe-fail-"+tc.name, "cuda:0")
				bound := []uint64{
					putDtype(g, "int8", 4, 256, 32), putDtype(g, float8E8M0Dtype, 4, 256, 2),
					putDtype(g, "int8", 4, 64, 64), putDtype(g, float8E8M0Dtype, 4, 64, 4),
				}
				ranks[1].failErr[tc.failKey] = status.Error(codes.Internal, tc.errMsg)
				req := parseATenGraph(t, testTPMoEFP4DSL)
				req.BoundInputHandles = bound

				if _, err := g.DefineFunction(ctx, req); err == nil || !strings.Contains(err.Error(), tc.errMsg) {
					t.Fatalf("DefineFunction(%s fail) err = %v, want %s", tc.name, err, tc.errMsg)
				}
				for r, m := range ranks {
					if len(m.tensors) != 4 {
						t.Fatalf("rank %d leaked handles after %s failure: live=%d want 4 originals", r, tc.name, len(m.tensors))
					}
				}
			})
		}
	})

	t.Run("clone_failure_rolls_back_all_narrow_and_materialized_handles", func(t *testing.T) {
		g, ranks := newGroup("tp-clone-fail", "cuda:0")
		hWU, hWD, hBD := put(g, 8, 6), put(g, 6, 8), put(g, 6)
		ranks[1].failErr["RunOps:clone"] = status.Error(codes.ResourceExhausted, "clone oom")

		if _, err := g.DefineFunction(ctx, testTPMLPGraph(t, []uint64{hWU, hWD, hBD})); err == nil || !strings.Contains(err.Error(), "clone oom") {
			t.Fatalf("DefineFunction(clone fail) err = %v, want clone oom", err)
		}
		for r, m := range ranks {
			if len(m.tensors) != 3 {
				t.Fatalf("rank %d leaked handles after clone failure: live=%d want 3 originals", r, len(m.tensors))
			}
		}
	})

	t.Run("raw_bf16_moe_plus_dense_mlp_preserves_fusion_ordering", func(t *testing.T) {
		g, ranks := newGroup("tp-moe-raw-cuda", "cuda:0")
		req := parseATenGraph(t, `%x: bf16[2, 6]
			%idx: i64[2, 2]
			%res: bf16[2, 6]
			bound %wg: bf16[8, 6]
			bound %wu: bf16[8, 6]
			bound %wd: bf16[6, 8]
			bound %w_gu: bf16[4, 16, 6]
			bound %w_dn: bf16[4, 6, 8]
			bound %rw: bf16[6]
			%wgt: bf16[6, 8] = aten.t.default(%wg)
			%dg: bf16[2, 8] = aten.mm.default(%x, %wgt)
			%wut: bf16[6, 8] = aten.t.default(%wu)
			%du: bf16[2, 8] = aten.mm.default(%x, %wut)
			%da: bf16[2, 8] = aten.silu.default(%dg)
			%dm: bf16[2, 8] = aten.mul.Tensor(%da, %du)
			%wdt: bf16[8, 6] = aten.t.default(%wd)
			%shared: bf16[2, 6] = aten.mm.default(%dm, %wdt)
			%fx: bf16[4, 6] = aten.repeat_interleave.self_int(%x, 2, 0)
			%idx1d: i64[4] = aten.reshape.default(%idx, [-1])
			%wgu_sel: bf16[4, 16, 6] = aten.index.Tensor(%w_gu, [%idx1d])
			%wgu_t: bf16[4, 6, 16] = aten.transpose.int(%wgu_sel, 1, 2)
			%fx_u: bf16[4, 1, 6] = aten.unsqueeze.default(%fx, 1)
			%gu_bmm: bf16[4, 1, 16] = aten.bmm.default(%fx_u, %wgu_t)
			%gu: bf16[4, 16] = aten.squeeze.dim(%gu_bmm, 1)
			(%eg: bf16[4, 8], %eu: bf16[4, 8]) = aten.chunk.default(%gu, 2, -1)
			%ea: bf16[4, 8] = aten.silu.default(%eg)
			%em: bf16[4, 8] = aten.mul.Tensor(%ea, %eu)
			%wdn_sel: bf16[4, 6, 8] = aten.index.Tensor(%w_dn, [%idx1d])
			%wdn_t: bf16[4, 8, 6] = aten.transpose.int(%wdn_sel, 1, 2)
			%em_u: bf16[4, 1, 8] = aten.unsqueeze.default(%em, 1)
			%dn_bmm: bf16[4, 1, 6] = aten.bmm.default(%em_u, %wdn_t)
			%dn: bf16[4, 6] = aten.squeeze.dim(%dn_bmm, 1)
			%dn3: bf16[2, 2, 6] = aten.view.default(%dn, [2, 2, 6])
			%routed: bf16[2, 6] = aten.sum.dim_IntList(%dn3, [1])
			%comb: bf16[2, 6] = aten.add.Tensor(%shared, %routed)
			%sum: bf16[2, 6] = aten.add.Tensor(%comb, %res)
			%norm: bf16[2, 6] = aten.rms_norm.default(%sum, [6], %rw, 1e-6)
			return %norm, %sum`)
		req.BoundInputHandles = []uint64{
			put(g, 8, 6), put(g, 8, 6), put(g, 6, 8),
			put(g, 4, 16, 6), put(g, 4, 6, 8), put(g, 6),
		}

		defResp, err := g.DefineFunction(ctx, req)
		if err != nil {
			t.Fatalf("DefineFunction(raw bf16 moe + dense mlp): %v", err)
		}
		wantShapes := [][]int64{{4, 6}, {4, 6}, {6, 4}, {4, 8, 6}, {4, 6, 4}, {6}}
		for r, m := range ranks {
			defined := m.funcs[g.functions[defResp.GetHandle()].rankHandles[r]]
			ops := opNamesOf(defined)
			arCount, mvCount := 0, 0
			for _, op := range ops {
				if op == TPAllReduceSumOp {
					arCount++
				}
				if op == bf16IndexedMatvecWorkerOp {
					mvCount++
				}
			}
			lastAR := len(ops) - 1 - slices.Index(slices.Clone(func() []string { s := slices.Clone(ops); slices.Reverse(s); return s }()), TPAllReduceSumOp)
			normIdx := slices.Index(ops, fusedAddRMSNormWorkerOp)
			if arCount != 1 || mvCount != 2 || !slices.Contains(ops, "aten.split_with_sizes.default") ||
				normIdx < 0 || normIdx <= lastAR || slices.Contains(ops, "aten.rms_norm.default") {
				t.Fatalf("rank %d unexpected ops (ar=%d mv=%d norm=%d lastAR=%d): %v", r, arCount, mvCount, normIdx, lastAR, ops)
			}
			for i, want := range wantShapes {
				if got := m.tensors[defined.GetBoundInputHandles()[i]]; !slices.Equal(got, want) {
					t.Fatalf("rank %d bound[%d] shape = %v, want %v", r, i, got, want)
				}
			}
			// 6 uploaded originals + 5 final sharded weights (wg, wu, wd, w_gu, w_dn) = 11 live tensors.
			if len(m.tensors) != 11 {
				t.Fatalf("rank %d live tensors = %d, want 11 (no leaked temp handles)", r, len(m.tensors))
			}
			for _, op := range m.sliceOps {
				if op.GetOp() == "aten.view.dtype" {
					t.Fatalf("rank %d non-e8m0 SplitHalves emitted unexpected %v", r, op)
				}
			}
		}
	})

	t.Run("raw_fp4_grouped_mm_fuses_before_tp_sharding", func(t *testing.T) {
		g, ranks := newGroup("tp-moe-fp4-grouped", "cuda:0")
		req := parseATenGraph(t, `%x: bf16[24, 64]
			%offs: i32[8]
			bound %w_gu: i8[8, 256, 32]
			bound %s_gu: e8m0[8, 256, 2]
			bound %w_dn: i8[8, 64, 64]
			bound %s_dn: e8m0[8, 64, 4]
			`+fp4GroupedDequantDSL("g_", "%w_gu", "%s_gu", "i8", "e8m0", "bf16", 8, 256, 64, 32)+`
			%wt_gu: bf16[8, 64, 256] = aten.transpose.int(%g_wd, 1, 2)
			%gu: bf16[24, 256] = aten._grouped_mm.default(%x, %wt_gu, offs=%offs)
			(%gate: bf16[24, 128], %up: bf16[24, 128]) = aten.chunk.default(%gu, 2, -1)
			%act: bf16[24, 128] = aten.silu.default(%gate)
			%mid: bf16[24, 128] = aten.mul.Tensor(%act, %up)
			%mid_c: bf16[24, 128] = aten.contiguous.default(%mid)
			`+fp4GroupedDequantDSL("d_", "%w_dn", "%s_dn", "i8", "e8m0", "bf16", 8, 64, 128, 32)+`
			%wt_dn: bf16[8, 128, 64] = aten.transpose.int(%d_wd, 1, 2)
			%out: bf16[24, 64] = aten._grouped_mm.default(%mid_c, %wt_dn, offs=%offs)
			return %out`)
		req.BoundInputHandles = []uint64{
			putDtype(g, "int8", 8, 256, 32), putDtype(g, float8E8M0Dtype, 8, 256, 2),
			putDtype(g, "int8", 8, 64, 64), putDtype(g, float8E8M0Dtype, 8, 64, 4),
		}

		defResp, err := g.DefineFunction(ctx, req)
		if err != nil {
			t.Fatalf("DefineFunction(raw fp4 grouped_mm): %v", err)
		}
		wantShapes := [][]int64{{8, 128, 32}, {8, 128, 2}, {8, 64, 32}, {8, 64, 2}}
		for r, m := range ranks {
			defined := m.funcs[g.functions[defResp.GetHandle()].rankHandles[r]]
			ops := opNamesOf(defined)
			wantOps := []string{
				fp4GroupedMMWorkerOp,
				"aten.chunk.default", "aten.silu.default", "aten.mul.Tensor", "aten.contiguous.default",
				fp4GroupedMMWorkerOp, TPAllReduceSumOp,
			}
			if !slices.Equal(ops, wantOps) {
				t.Fatalf("rank %d ops = %v, want %v", r, ops, wantOps)
			}
			for i, want := range wantShapes {
				if got := m.tensors[defined.GetBoundInputHandles()[i]]; !slices.Equal(got, want) {
					t.Fatalf("rank %d bound[%d] shape = %v, want %v", r, i, got, want)
				}
			}
			// 4 uploaded originals + 4 final sharded weights = 8 live tensors (temp halves freed).
			if len(m.tensors) != 8 {
				t.Fatalf("rank %d live tensors = %d, want 8", r, len(m.tensors))
			}
		}
	})

	t.Run("raw_fp8_block_linear_fuses_before_tp_sharding", func(t *testing.T) {
		fp8MM := func(pfx, x, w, s string, n, k, bn, bk int) string {
			sn, sk := n/bn, k/bk
			return fmt.Sprintf(`
				%%%swf: bf16[%d, %d] = aten._to_copy.default(%s, dtype=bf16)
				%%%sw4: bf16[%d, %d, %d, %d] = aten.reshape.default(%%%swf, [%d, %d, %d, %d])
				%%%ssf: bf16[%d, %d] = aten._to_copy.default(%s, dtype=bf16)
				%%%ss4: bf16[%d, 1, %d, 1] = aten.reshape.default(%%%ssf, [%d, 1, %d, 1])
				%%%sm: bf16[%d, %d, %d, %d] = aten.mul.Tensor(%%%sw4, %%%ss4)
				%%%sdq: bf16[%d, %d] = aten.reshape.default(%%%sm, [%d, %d])
				%%%st: bf16[%d, %d] = aten.t.default(%%%sdq)
				%%%sy: bf16[4, %d] = aten.mm.default(%s, %%%st)`,
				pfx, n, k, w, pfx, sn, bn, sk, bk, pfx, sn, bn, sk, bk,
				pfx, sn, sk, s, pfx, sn, sk, pfx, sn, sk,
				pfx, sn, bn, sk, bk, pfx, pfx, pfx, n, k, pfx, n, k,
				pfx, k, n, pfx, pfx, n, x, pfx)
		}
		g, ranks := newGroup("tp-fp8-linear", "cuda:0")
		req := parseATenGraph(t, `%x: bf16[4, 64]
			bound %w1: fp8[128, 64]
			bound %s1: f32[4, 2]
			bound %w3: fp8[128, 64]
			bound %s3: f32[4, 2]
			bound %w2: fp8[64, 128]
			bound %s2: f32[2, 4]`+
			fp8MM("g_", "%x", "%w1", "%s1", 128, 64, 32, 32)+
			fp8MM("u_", "%x", "%w3", "%s3", 128, 64, 32, 32)+`
			%act: bf16[4, 128] = aten.silu.default(%g_y)
			%mid: bf16[4, 128] = aten.mul.Tensor(%act, %u_y)`+
			fp8MM("d_", "%mid", "%w2", "%s2", 64, 128, 32, 32)+`
			return %d_y`)
		req.BoundInputHandles = []uint64{
			put(g, 128, 64), put(g, 4, 2),
			put(g, 128, 64), put(g, 4, 2),
			put(g, 64, 128), put(g, 2, 4),
		}

		defResp, err := g.DefineFunction(ctx, req)
		if err != nil {
			t.Fatalf("DefineFunction(raw fp8 block linear): %v", err)
		}
		wantOps := []string{
			"aten.cat.default", "aten.cat.default", fp8BlockLinearWorkerOp,
			"aten.split_with_sizes.default", "aten.contiguous.default", "aten.contiguous.default",
			"aten.silu.default", "aten.mul.Tensor",
			fp8BlockLinearWorkerOp, TPAllReduceSumOp,
		}
		wantShapes := [][]int64{{64, 64}, {2, 2}, {64, 64}, {2, 2}, {64, 64}, {2, 2}}
		for r, m := range ranks {
			defined := m.funcs[g.functions[defResp.GetHandle()].rankHandles[r]]
			if ops := opNamesOf(defined); !slices.Equal(ops, wantOps) {
				t.Fatalf("rank %d ops = %v, want %v", r, ops, wantOps)
			}
			for i, want := range wantShapes {
				if got := m.tensors[defined.GetBoundInputHandles()[i]]; !slices.Equal(got, want) {
					t.Fatalf("rank %d bound[%d] shape = %v, want %v", r, i, got, want)
				}
			}
			// 6 uploaded originals + 6 sharded tensors (3 weights + 3 scales) = 12 live tensors.
			if len(m.tensors) != 12 {
				t.Fatalf("rank %d live tensors = %d, want 12", r, len(m.tensors))
			}
		}
	})
}

func TestTPSessionGroup_SpeculativeWhileLoop(t *testing.T) {
	ctx := t.Context()
	ngram, markov := pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM, pb.SpeculationDrafter_SPECULATION_DRAFTER_MARKOV
	must := func(err error, msg string) {
		t.Helper()
		if err != nil {
			t.Fatalf("%s: %v", msg, err)
		}
	}
	specDef := func(sid string) *pb.DefineFunctionRequest {
		return &pb.DefineFunctionRequest{
			SessionId: sid, Name: "spec_decode_loop", NumInputs: 1, OutputSlots: []uint32{0},
			Ops: []*pb.FunctionOp{{
				Op:        "vxpu.while_loop",
				WhileLoop: &pb.WhileLoopOp{CarriedSlots: []uint32{0}, Speculation: &pb.WhileLoopSpeculationPlan{MaxDraftDepth: 4, InitialDraftDepth: 3}},
			}},
		}
	}
	specStats := func(d pb.SpeculationDrafter, high bool) *pb.SpeculationRunStats {
		if high {
			return &pb.SpeculationRunStats{
				ActiveDepth: 3, ActiveDrafter: d, DecodeSteps: 40,
				DraftedByPosition: []int64{40, 40, 40, 40}, AcceptedByPosition: []int64{38, 36, 34, 32},
				BaseStepCount: 10, BaseStepTotalMs: 100, VerifyStepCount: 10, VerifyStepTotalMs: 110,
			}
		}
		return &pb.SpeculationRunStats{
			ActiveDepth: 3, ActiveDrafter: d, DecodeSteps: 16,
			DraftedByPosition: []int64{16, 16, 16, 0}, AcceptedByPosition: []int64{0, 0, 0, 0},
			BaseStepCount: 10, BaseStepTotalMs: 100, VerifyStepCount: 10, VerifyStepTotalMs: 150,
		}
	}

	t.Run("UnaryLockstepRank0AuthoritativeAndCleanup", func(t *testing.T) {
		const sid = "tp-spec-4"
		ranks, sessions := make([]*mockTPRank, 4), make([]TPRankSession, 4)
		for r := range ranks {
			ranks[r] = newMockTPRank(fmt.Sprintf("r%d-spec", r), uint64((r+1)*100))
			sessions[r] = TPRankSession{Client: ranks[r], SessionID: ranks[r].sid}
		}
		group, err := NewTPSessionGroup(sid, sessions, "cuda:0", false)
		must(err, "NewTPSessionGroup")
		srv := NewServer(nil, "", "", "")
		must(srv.RegisterTPSession(group), "RegisterTPSession")
		inResp, err := srv.PutTensor(ctx, &pb.PutTensorRequest{SessionId: sid, Shape: []int64{1, 1}, Dtype: "int64"})
		must(err, "PutTensor")
		fn1Resp, err := srv.DefineFunction(ctx, specDef(sid))
		must(err, "DefineFunction(fn1)")
		fn1 := fn1Resp.GetHandle()

		// Rank 0 returns authoritative stats; ranks 1..3 return contradictory stats that must be ignored.
		r0Stats, r0Idx := []*pb.SpeculationRunStats{specStats(ngram, false), specStats(markov, true), nil, nil}, 0
		ranks[0].callSpec = func(*pb.CallFunctionRequest) *pb.SpeculationRunStats { st := r0Stats[r0Idx]; r0Idx++; return st }
		for r := 1; r < len(ranks); r++ {
			ranks[r].callSpec = func(req *pb.CallFunctionRequest) *pb.SpeculationRunStats {
				return specStats(req.GetSpeculationDrafter(), req.GetSpeculationDrafter() == ngram)
			}
		}
		for i, tc := range []struct {
			overrideDepth *uint32
			wantDepth     uint32
			wantDrafter   *pb.SpeculationDrafter
		}{
			{nil, 3, &ngram}, {nil, 3, &markov}, {nil, 4, &markov}, {proto.Uint32(0), 0, nil},
		} {
			_, err := srv.CallFunction(ctx, &pb.CallFunctionRequest{
				SessionId: sid, Handle: fn1, InputHandles: []uint64{inResp.GetTensor().GetHandle()}, SpeculationDepth: tc.overrideDepth,
			})
			must(err, fmt.Sprintf("CallFunction[%d]", i))
			for r, m := range ranks {
				got := m.callReqs[i]
				if got.SpeculationDepth == nil || got.GetSpeculationDepth() != tc.wantDepth ||
					(tc.wantDrafter == nil) != (got.SpeculationDrafter == nil) ||
					(tc.wantDrafter != nil && got.GetSpeculationDrafter() != *tc.wantDrafter) {
					t.Fatalf("call %d rank %d = (%v, %v), want (%d, %v)", i, r, got.SpeculationDepth, got.SpeculationDrafter, tc.wantDepth, tc.wantDrafter)
				}
			}
		}

		// FreeFunctions forgets fn1 only; CloseSession racing DefineFunction forgets fn2 without leaking fn3.
		fn2Resp, err := srv.DefineFunction(ctx, specDef(sid))
		must(err, "DefineFunction(fn2)")
		fn2 := fn2Resp.GetHandle()
		_, err = srv.FreeFunctions(ctx, &pb.FreeFunctionsRequest{SessionId: sid, Handles: []uint64{fn1}})
		must(err, "FreeFunctions(fn1)")
		if _, _, ok1 := srv.speculativeLoops.choose(sid, fn1); ok1 {
			t.Fatalf("fn1 still registered after FreeFunctions")
		}
		if _, _, ok2 := srv.speculativeLoops.choose(sid, fn2); !ok2 {
			t.Fatalf("fn2 unexpectedly forgotten when freeing fn1")
		}
		ranks[0].onDefine = func(context.Context) {
			if _, err := srv.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid}); err != nil {
				t.Errorf("concurrent CloseSession: %v", err)
			}
		}
		if _, err := srv.DefineFunction(ctx, specDef(sid)); status.Code(err) != codes.NotFound {
			t.Fatalf("raced DefineFunction err = %v, want NotFound", err)
		}
		for _, h := range []uint64{fn2, ranks[0].nextF} {
			if _, _, ok := srv.speculativeLoops.choose(sid, h); ok {
				t.Fatalf("handle %d still registered after CloseSession", h)
			}
		}
	})

	t.Run("TensorStreamLockstepAndRank0Updates", func(t *testing.T) {
		streamCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()
		r0 := &mockTPRankServer{rank: newMockTPRank("r0-spec-stream", 10), device: "cuda:0"}
		r1 := &mockTPRankServer{rank: newMockTPRank("r1-spec-stream", 200), device: "cuda:1"}
		srv := NewServer(nil, "", "", "")
		srv.UseExternalExecutors(streamCtx, []string{startFakeWorkerServer(t, r0), startFakeWorkerServer(t, r1)})
		client := startRouterGRPC(t, srv)

		sess, err := client.CreateSession(streamCtx, &pb.CreateSessionRequest{Device: "cuda:tp=2"})
		must(err, "CreateSession")
		sid := sess.GetSessionId()
		inResp, err := client.PutTensor(streamCtx, &pb.PutTensorRequest{SessionId: sid, Shape: []int64{1, 1}, Dtype: "int64"})
		must(err, "PutTensor")
		defResp, err := client.DefineFunction(streamCtx, specDef(sid))
		must(err, "DefineFunction")
		fn := defResp.GetHandle()
		r0.streamSyncSpecUpdates = func(id uint64) []*pb.FunctionSpeculationUpdate {
			if id != 1 {
				return nil
			}
			return []*pb.FunctionSpeculationUpdate{{FunctionHandle: fn, Stats: specStats(ngram, false)}}
		}
		r1.streamSyncSpecUpdates = func(id uint64) []*pb.FunctionSpeculationUpdate {
			if id != 1 {
				return nil
			}
			return []*pb.FunctionSpeculationUpdate{{FunctionHandle: fn, Stats: specStats(ngram, true)}}
		}

		st, err := client.TensorStream(streamCtx)
		must(err, "TensorStream")
		must(st.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_OpenStream{OpenStream: &pb.StreamOpen{SessionId: sid}}}), "Send(Open)")
		_, err = st.Recv()
		must(err, "Recv(Opened)")
		for n := uint64(1); n <= 2; n++ {
			must(st.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_CallFunction{CallFunction: &pb.StreamCallFunction{
				FunctionHandle: fn, InputHandles: []uint64{inResp.GetTensor().GetHandle()}, OutputHandles: []uint64{tpClientHandleMin + n},
			}}}), "Send(Call)")
			must(st.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_Sync{Sync: &pb.StreamSync{RequestId: n, Wait: proto.Bool(true)}}}), "Send(Sync)")
			_, err = st.Recv()
			must(err, "Recv(Sync)")
		}
		must(st.CloseSend(), "CloseSend")
		if _, err := st.Recv(); !errors.Is(err, io.EOF) {
			t.Fatalf("trailing Recv = %v, want EOF", err)
		}
		for i, want := range []struct {
			idx     int
			depth   uint32
			drafter pb.SpeculationDrafter
		}{{0, 3, ngram}, {2, 3, markov}} {
			cf0, cf1 := r0.streamFrames[want.idx].GetCallFunction(), r1.streamFrames[want.idx].GetCallFunction()
			if cf0.GetSpeculationDepth() != want.depth || cf0.GetSpeculationDrafter() != want.drafter ||
				cf1.GetSpeculationDepth() != want.depth || cf1.GetSpeculationDrafter() != want.drafter {
				t.Fatalf("stream call %d got r0=(%d,%v) r1=(%d,%v), want (%d,%v)",
					i, cf0.GetSpeculationDepth(), cf0.GetSpeculationDrafter(), cf1.GetSpeculationDepth(), cf1.GetSpeculationDrafter(), want.depth, want.drafter)
			}
		}
	})
}
