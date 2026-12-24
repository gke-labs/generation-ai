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
	"os"
	"strings"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const tpuNativeWhileLoopSupportedMsg = "TPU executor now supports NATIVE WhileLoopOp — update the Go TPU planner pass to emit NATIVE and benchmark"

// tpuNativeWhileLoopReq builds a 2-step counter WhileLoopOp that requests native whole-graph lowering.
func tpuNativeWhileLoopReq(sessionID string) *pb.DefineFunctionRequest {
	return &pb.DefineFunctionRequest{
		SessionId: sessionID,
		Name:      "tpu_native_while_loop_canary",
		NumInputs: 1,
		Ops: []*pb.FunctionOp{{WhileLoop: &pb.WhileLoopOp{
			Cond:         &pb.FunctionSubgraph{NumInputs: 1, Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(2)}}}, OutputSlots: []uint32{1}},
			Body:         &pb.FunctionSubgraph{NumInputs: 1, Ops: []*pb.FunctionOp{{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(1)}}}, OutputSlots: []uint32{1}},
			CarriedSlots: []uint32{0},
			Lowering:     pb.WhileLoopLowering_WHILE_LOOP_LOWERING_NATIVE,
		}}},
		OutputSlots: []uint32{1},
		Compile:     true,
	}
}

// assertTPUNativeWhileLoopFallback checks that stats reports EAGER_FALLBACK with
// a non-empty compile_error for fnHandle. It returns an actionable canary error
// when the TPU executor reports COMPILED.
func assertTPUNativeWhileLoopFallback(stats *pb.GetSessionStatsResponse, fnHandle uint64) error {
	for _, fn := range stats.GetFunctions() {
		if fn.GetHandle() != fnHandle {
			continue
		}
		switch fn.GetCompileStatus() {
		case pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED:
			return fmt.Errorf("%s (backend=%q)", tpuNativeWhileLoopSupportedMsg, fn.GetCompileBackend())
		case pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK:
			if strings.TrimSpace(fn.GetCompileError()) == "" {
				return fmt.Errorf("function %d reported EAGER_FALLBACK without compile_error", fnHandle)
			}
			return nil
		default:
			return fmt.Errorf("function %d compile_status = %s, want EAGER_FALLBACK", fnHandle, fn.GetCompileStatus())
		}
	}
	return fmt.Errorf("function %d missing from GetSessionStats", fnHandle)
}

func TestTPUNativeWhileLoopFallbackReporting(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	srv := NewServer(nil, "", "", "")
	srv.UseLocalAgent(startAgent(t, &fakeAgent{endpoint: startFakeWorkerServer(t, worker)}))
	client := startRouterGRPC(t, srv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "tpu:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()
	defResp, err := client.DefineFunction(ctx, tpuNativeWhileLoopReq(sid))
	if err != nil {
		t.Fatalf("DefineFunction: %v", err)
	}
	worker.mu.Lock()
	forwarded := append([]*pb.DefineFunctionRequest(nil), worker.definedReqs...)
	worker.mu.Unlock()
	if len(forwarded) != 1 || forwarded[0].GetOps()[0].GetWhileLoop().GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_NATIVE || !forwarded[0].GetCompile() {
		t.Fatalf("router did not preserve NATIVE WhileLoopOp: %+v", forwarded)
	}

	fnHandle := defResp.GetHandle()
	for _, tc := range []struct {
		name, errText, wantErr string
		status                 pb.FunctionCompileStatus
	}{
		{"eager_fallback_with_error", "higher_order.while_loop unsupported", "", pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK},
		{"compiled_triggers_canary", "", tpuNativeWhileLoopSupportedMsg, pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED},
		{"eager_fallback_missing_error", "", "without compile_error", pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK},
		{"uncompiled_rejected", "", "want EAGER_FALLBACK", pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_UNCOMPILED},
	} {
		t.Run(tc.name, func(t *testing.T) {
			worker.mu.Lock()
			worker.statsResp[sid] = &pb.GetSessionStatsResponse{
				SessionId: sid,
				Device:    "tpu:0",
				Functions: []*pb.FunctionStatsInfo{{Handle: fnHandle, Name: "tpu_native_while_loop_canary", CompileStatus: tc.status, CompileBackend: "tpu", CompileError: tc.errText}},
			}
			worker.mu.Unlock()
			stats, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid})
			if err != nil {
				t.Fatalf("GetSessionStats: %v", err)
			}
			gotErr := assertTPUNativeWhileLoopFallback(stats, fnHandle)
			if tc.wantErr == "" && gotErr != nil {
				t.Fatalf("unexpected error: %v", gotErr)
			}
			if tc.wantErr != "" && (gotErr == nil || !strings.Contains(gotErr.Error(), tc.wantErr)) {
				t.Fatalf("error = %v, want substring %q", gotErr, tc.wantErr)
			}
		})
	}
}

func TestTPUNativeWhileLoopCanaryLiveTPU(t *testing.T) {
	endpoint := strings.TrimSpace(os.Getenv("VXPU_TEST_TPU_ENDPOINT"))
	if endpoint == "" {
		t.Skip("VXPU_TEST_TPU_ENDPOINT not set")
	}
	ctx := t.Context()
	must := func(op string, err error) {
		t.Helper()
		if err != nil {
			t.Fatalf("%s: %v", op, err)
		}
	}
	conn, err := grpc.NewClient(endpoint, grpc.WithTransportCredentials(insecure.NewCredentials()))
	must("grpc.NewClient", err)
	t.Cleanup(func() { _ = conn.Close() })
	client := pb.NewTensorWorkerClient(conn)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "tpu:0"})
	must("CreateSession", err)
	sid := sess.GetSessionId()
	t.Cleanup(func() {
		closeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		_, _ = client.CloseSession(closeCtx, &pb.CloseSessionRequest{SessionId: sid})
	})

	putResp, err := client.PutTensor(ctx, &pb.PutTensorRequest{SessionId: sid, Dtype: "int64", Data: make([]byte, 8)})
	must("PutTensor", err)
	defResp, err := client.DefineFunction(ctx, tpuNativeWhileLoopReq(sid))
	must("DefineFunction", err)
	callResp, err := client.CallFunction(ctx, &pb.CallFunctionRequest{SessionId: sid, Handle: defResp.GetHandle(), InputHandles: []uint64{putResp.GetTensor().GetHandle()}})
	must("CallFunction", err)
	if len(callResp.GetOutputs()) != 1 {
		t.Fatalf("CallFunction outputs = %d, want 1", len(callResp.GetOutputs()))
	}
	getResp, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: callResp.GetOutputs()[0].GetHandle()})
	must("GetTensor", err)
	if len(getResp.GetData()) != 8 || binary.LittleEndian.Uint64(getResp.GetData()) != 2 {
		t.Fatalf("loop output bytes = %x, want int64(2)", getResp.GetData())
	}
	stats, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid})
	must("GetSessionStats", err)
	must("assertTPUNativeWhileLoopFallback", assertTPUNativeWhileLoopFallback(stats, defResp.GetHandle()))
}
