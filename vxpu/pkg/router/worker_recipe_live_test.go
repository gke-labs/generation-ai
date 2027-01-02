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
	"errors"
	"fmt"
	"reflect"
	"slices"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type stubRecipeWorker struct {
	pb.TensorWorkerClient
	sessionID    string
	now          time.Time
	nextFn       uint64
	nextTensor   uint64
	liveFuncs    map[uint64]*pb.DefineFunctionRequest
	liveTensors  map[uint64]*pb.GetTensorResponse
	callCounts   map[uint64]int
	defineCounts map[string]int
	onCall       func(req *pb.DefineFunctionRequest, callNum int, inputs []uint64) ([]*pb.GetTensorResponse, time.Duration, error)
	onGetTensor  func(readNum int) error
	onSync       func(syncNum int) error
	getCount     int
	syncCount    int
}

func newStubRecipeWorker(sessionID string) *stubRecipeWorker {
	return &stubRecipeWorker{
		sessionID:    sessionID,
		now:          time.Unix(1_700_000_000, 0),
		liveFuncs:    make(map[uint64]*pb.DefineFunctionRequest),
		liveTensors:  make(map[uint64]*pb.GetTensorResponse),
		callCounts:   make(map[uint64]int),
		defineCounts: make(map[string]int),
	}
}

func (w *stubRecipeWorker) DefineFunction(_ context.Context, req *pb.DefineFunctionRequest, _ ...grpc.CallOption) (*pb.DefineFunctionResponse, error) {
	if req.GetSessionId() != w.sessionID {
		return nil, fmt.Errorf("unexpected session %q", req.GetSessionId())
	}
	w.nextFn++
	w.liveFuncs[w.nextFn] = proto.CloneOf(req)
	w.defineCounts[functionGraphSignature(req)]++
	return &pb.DefineFunctionResponse{Handle: w.nextFn, NumInputs: req.GetNumInputs(), NumOutputs: uint32(len(req.GetOutputSlots()))}, nil
}

func (w *stubRecipeWorker) CallFunction(_ context.Context, req *pb.CallFunctionRequest, _ ...grpc.CallOption) (*pb.CallFunctionResponse, error) {
	fnReq, ok := w.liveFuncs[req.GetHandle()]
	if req.GetSessionId() != w.sessionID || !ok {
		return nil, fmt.Errorf("invalid call session=%q handle=%d", req.GetSessionId(), req.GetHandle())
	}
	w.callCounts[req.GetHandle()]++
	outs, dur, err := w.onCall(fnReq, w.callCounts[req.GetHandle()], req.GetInputHandles())
	if err != nil {
		return nil, err
	}
	w.now = w.now.Add(dur)
	metas := make([]*pb.TensorMeta, len(outs))
	for i, out := range outs {
		w.nextTensor++
		cloned := proto.CloneOf(out)
		cloned.Tensor.Handle = w.nextTensor
		w.liveTensors[w.nextTensor] = cloned
		metas[i] = proto.CloneOf(cloned.Tensor)
	}
	return &pb.CallFunctionResponse{Outputs: metas}, nil
}

func (w *stubRecipeWorker) GetTensor(_ context.Context, req *pb.GetTensorRequest, _ ...grpc.CallOption) (*pb.GetTensorResponse, error) {
	w.getCount++
	if w.onGetTensor != nil {
		if err := w.onGetTensor(w.getCount); err != nil {
			return nil, err
		}
	}
	t, ok := w.liveTensors[req.GetHandle()]
	if req.GetSessionId() != w.sessionID || !ok {
		return nil, fmt.Errorf("unknown tensor handle %d", req.GetHandle())
	}
	return proto.CloneOf(t), nil
}

func (w *stubRecipeWorker) Sync(_ context.Context, req *pb.SyncRequest, _ ...grpc.CallOption) (*pb.SyncResponse, error) {
	if req.GetSessionId() != w.sessionID {
		return nil, fmt.Errorf("unexpected session %q", req.GetSessionId())
	}
	w.syncCount++
	if w.onSync != nil {
		if err := w.onSync(w.syncCount); err != nil {
			return nil, err
		}
	}
	return &pb.SyncResponse{}, nil
}

func (w *stubRecipeWorker) FreeFunctions(_ context.Context, req *pb.FreeFunctionsRequest, _ ...grpc.CallOption) (*pb.FreeFunctionsResponse, error) {
	if req.GetSessionId() != w.sessionID {
		return nil, fmt.Errorf("unexpected session %q", req.GetSessionId())
	}
	for _, h := range req.GetHandles() {
		delete(w.liveFuncs, h)
	}
	return &pb.FreeFunctionsResponse{FreedCount: uint64(len(req.GetHandles()))}, nil
}

func (w *stubRecipeWorker) FreeTensors(_ context.Context, req *pb.FreeTensorsRequest, _ ...grpc.CallOption) (*pb.FreeTensorsResponse, error) {
	if req.GetSessionId() != w.sessionID {
		return nil, fmt.Errorf("unexpected session %q", req.GetSessionId())
	}
	for _, h := range req.GetHandles() {
		delete(w.liveTensors, h)
	}
	return &pb.FreeTensorsResponse{FreedCount: uint64(len(req.GetHandles()))}, nil
}

func TestWorkerRecipeSearch_LiveValidateBenchmarkAndStore(t *testing.T) {
	req, sampleInputs := testRecipeReq(101, 102), []uint64{10, 11, 12}
	baseOut0, baseOut1 := makeBF16Tensor([]int64{2}, 0x3f80, 0xc000), makeBF16Tensor([]int64{2}, 0x4040, 0xbf80)
	nearOut0 := makeBF16Tensor([]int64{2}, 0x3f81, 0xc000) // within default bf16 tol
	badOut0 := makeBF16Tensor([]int64{2}, 0x4000, 0xc000)  // diverges beyond tol
	nanOut0 := makeBF16Tensor([]int64{2}, 0x7fc0, 0xc000)  // NaN

	stub := newStubRecipeWorker("sess-1")
	stub.onCall = func(fnReq *pb.DefineFunctionRequest, callNum int, inputs []uint64) ([]*pb.GetTensorResponse, time.Duration, error) {
		if !slices.Equal(inputs, sampleInputs) {
			return nil, 0, fmt.Errorf("inputs = %v, want %v", inputs, sampleInputs)
		}
		switch hasNorm, hasHoriz := hasOp(fnReq, fusedAddRMSNormWorkerOp), hasOp(fnReq, "aten.split_with_sizes.default"); {
		case hasNorm && hasHoriz:
			if callNum == 1 {
				return []*pb.GetTensorResponse{baseOut0, baseOut1}, 10 * time.Microsecond, nil
			}
			return []*pb.GetTensorResponse{badOut0, baseOut1}, 10 * time.Microsecond, nil // replay #2 divergence
		case !hasNorm && hasHoriz:
			return []*pb.GetTensorResponse{nanOut0, baseOut1}, 20 * time.Microsecond, nil
		case hasNorm && !hasHoriz:
			return []*pb.GetTensorResponse{nearOut0, baseOut1}, 60 * time.Microsecond, nil
		default:
			return []*pb.GetTensorResponse{baseOut0, baseOut1}, 100 * time.Microsecond, nil
		}
	}

	cfg := WorkerRecipeConfig{
		Client: stub, SessionID: "sess-1", InputHandles: sampleInputs,
		WarmupRuns: 2, TimedRuns: 4, TokensPerStep: 2, now: func() time.Time { return stub.now },
	}
	store := NewOptimizationRecipeStore()
	var rejected []RejectedOptimizationCandidate
	best, err := SearchOptimizationRecipe(req, "cuda:0", OptimizationRecipeSearchConfig{
		MaxTrials: 12, Seed: 42, Store: store,
		Validator:  NewWorkerRecipeValidator(t.Context(), cfg),
		OnRejected: func(c RejectedOptimizationCandidate) { rejected = append(rejected, c) },
	}, NewWorkerRecipeEvaluator(t.Context(), cfg))
	if err != nil {
		t.Fatalf("SearchOptimizationRecipe: %v", err)
	}
	if len(rejected) != 2 || best.MicrosPerStep != 60 || best.TokensPerSec != 2e6/60 {
		t.Fatalf("rejected=%d best=(%.2f us, %.2f tok/s), want rejected=2 best=(60, %.2f)", len(rejected), best.MicrosPerStep, best.TokensPerSec, 2e6/60)
	}
	replayed, summary, err := ApplyOptimizationRecipe(req, "cuda:0", best)
	if err != nil || !slices.Equal(ruleNames(summary), []string{fusedAddRMSNormRuleName}) || !hasOp(replayed, fusedAddRMSNormWorkerOp) {
		t.Fatalf("winning recipe replay err=%v summary=%v", err, ruleNames(summary))
	}
	if stored, ok := store.Get(functionGraphSignature(req), "cuda:0"); !ok || !reflect.DeepEqual(stored, best) {
		t.Fatalf("store.Get = (%v, %+v), want (true, %+v)", ok, stored, best)
	}
	if got := stub.defineCounts[functionGraphSignature(req)]; got != 3 {
		t.Fatalf("baseline DefineFunction count = %d, want 3 (cached reference + disabled candidate validation + benchmark)", got)
	}
	if len(stub.liveFuncs) != 0 || len(stub.liveTensors) != 0 {
		t.Fatalf("leaked handles: liveFuncs=%d liveTensors=%d", len(stub.liveFuncs), len(stub.liveTensors))
	}
}

func TestWorkerRecipeLive_CleanupOnErrors(t *testing.T) {
	req, inputs := testRecipeReq(101, 102), []uint64{10, 11, 12}
	okOut := []*pb.GetTensorResponse{makeBF16Tensor([]int64{2}, 0x3f80, 0xc000), makeBF16Tensor([]int64{2}, 0x4040, 0xbf80)}
	assertNoLeaks := func(t *testing.T, stub *stubRecipeWorker) {
		t.Helper()
		if len(stub.liveFuncs) != 0 || len(stub.liveTensors) != 0 {
			t.Fatalf("leaked handles: liveFuncs=%d liveTensors=%d", len(stub.liveFuncs), len(stub.liveTensors))
		}
	}

	t.Run("validator GetTensor and replay 2 errors free all handles", func(t *testing.T) {
		stub := newStubRecipeWorker("sess-1")
		stub.onCall = func(*pb.DefineFunctionRequest, int, []uint64) ([]*pb.GetTensorResponse, time.Duration, error) {
			return okOut, 10 * time.Microsecond, nil
		}
		stub.onGetTensor = func(readNum int) error {
			if readNum == 2 {
				return errors.New("readback failed")
			}
			return nil
		}
		val := NewWorkerRecipeValidator(t.Context(), WorkerRecipeConfig{Client: stub, SessionID: "sess-1", InputHandles: inputs})
		if err := val(req, req, OptimizationRecipe{}); err == nil {
			t.Fatal("validator succeeded on GetTensor error, want error")
		}
		assertNoLeaks(t, stub)

		stub.onGetTensor = nil
		stub.onCall = func(_ *pb.DefineFunctionRequest, callNum int, _ []uint64) ([]*pb.GetTensorResponse, time.Duration, error) {
			if callNum == 2 {
				return nil, 0, errors.New("cuda graph replay fault")
			}
			return okOut, 10 * time.Microsecond, nil
		}
		if err := val(req, req, OptimizationRecipe{}); err == nil {
			t.Fatal("validator succeeded on replay 2 error, want error")
		}
		assertNoLeaks(t, stub)
	})

	t.Run("evaluator timed call and post-timing Sync errors free all handles", func(t *testing.T) {
		stub := newStubRecipeWorker("sess-1")
		stub.onCall = func(_ *pb.DefineFunctionRequest, callNum int, _ []uint64) ([]*pb.GetTensorResponse, time.Duration, error) {
			if callNum == 3 {
				return nil, 0, errors.New("timed call fault")
			}
			return okOut, 15 * time.Microsecond, nil
		}
		eval := NewWorkerRecipeEvaluator(t.Context(), WorkerRecipeConfig{
			Client: stub, SessionID: "sess-1", InputHandles: inputs, WarmupRuns: 1, TimedRuns: 3,
			now: func() time.Time { return stub.now },
		})
		if _, _, err := eval(req, OptimizationRecipe{}); err == nil {
			t.Fatal("evaluator succeeded on timed call error, want error")
		}
		assertNoLeaks(t, stub)

		stub.onCall = func(*pb.DefineFunctionRequest, int, []uint64) ([]*pb.GetTensorResponse, time.Duration, error) {
			return okOut, 15 * time.Microsecond, nil
		}
		stub.syncCount = 0
		stub.onSync = func(syncNum int) error {
			if syncNum == 2 {
				return errors.New("post-timing sync fault")
			}
			return nil
		}
		if _, _, err := eval(req, OptimizationRecipe{}); err == nil {
			t.Fatal("evaluator succeeded on Sync error, want error")
		}
		assertNoLeaks(t, stub)
	})
}
