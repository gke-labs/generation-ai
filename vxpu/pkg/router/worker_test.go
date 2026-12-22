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
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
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
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

type fakeTensor struct {
	shape []int64
	dtype string
	data  []byte
}

type fakeWorkerSession struct {
	device     string
	managed    bool
	nextHandle uint64
	tensors    map[uint64]fakeTensor
}

type fakeTensorWorker struct {
	pb.UnimplementedTensorWorkerServer

	mu               sync.Mutex
	sessionPrefix    string
	nextSessID       int
	sessions         map[string]*fakeWorkerSession
	calls            map[string]int
	nextErr          map[string]error
	statusResp       *pb.GetWorkerStatusResponse
	statusBlock      <-chan struct{}
	createHook       func(context.Context)
	deviceProps      *pb.DeviceProperties
	statsResp        map[string]*pb.GetSessionStatsResponse
	statsStarted     chan struct{}
	statsBlock       <-chan struct{}
	syncWaits        []*bool
	loadWeightsCalls []*pb.LoadModelWeightsRequest
	onLoadWeights    func(*pb.LoadModelWeightsRequest, func() uint64) (*pb.LoadModelWeightsResponse, error)
	freeTensorCalls  []*pb.FreeTensorsRequest
	definedReqs      []*pb.DefineFunctionRequest
	callLoopCalls    []*pb.CallFunctionLoopRequest
}

func newFakeTensorWorker() *fakeTensorWorker {
	return &fakeTensorWorker{
		sessions:  make(map[string]*fakeWorkerSession),
		calls:     make(map[string]int),
		nextErr:   make(map[string]error),
		statsResp: make(map[string]*pb.GetSessionStatsResponse),
	}
}

func (w *fakeTensorWorker) GetWorkerStatus(ctx context.Context, _ *pb.GetWorkerStatusRequest) (*pb.GetWorkerStatusResponse, error) {
	w.mu.Lock()
	if err := w.recordCallLocked("GetWorkerStatus"); err != nil {
		w.mu.Unlock()
		return nil, err
	}
	block := w.statusBlock
	resp := proto.CloneOf(w.statusResp)
	var active int32
	for _, sess := range w.sessions {
		if !sess.managed {
			active++
		}
	}
	w.mu.Unlock()

	if block != nil {
		select {
		case <-block:
		case <-ctx.Done():
			return nil, status.FromContextError(ctx.Err()).Err()
		}
	}
	if resp != nil {
		return resp, nil
	}
	return &pb.GetWorkerStatusResponse{
		Device:         "cuda:0",
		ActiveSessions: active,
	}, nil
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

func (w *fakeTensorWorker) CreateSession(ctx context.Context, req *pb.CreateSessionRequest) (*pb.CreateSessionResponse, error) {
	w.mu.Lock()
	hook := w.createHook
	w.mu.Unlock()
	if hook != nil {
		hook(ctx)
	}

	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("CreateSession"); err != nil {
		return nil, err
	}
	w.nextSessID++
	sid := fmt.Sprintf("sess-%d", w.nextSessID)
	if w.sessionPrefix != "" {
		sid = fmt.Sprintf("%s-%s", w.sessionPrefix, sid)
	}
	dev := req.GetDevice()
	if dev == "" {
		dev = "cuda:0"
	}
	w.sessions[sid] = &fakeWorkerSession{
		device:  dev,
		tensors: make(map[uint64]fakeTensor),
	}
	return &pb.CreateSessionResponse{
		SessionId:        sid,
		Device:           dev,
		DeviceProperties: proto.CloneOf(w.deviceProps),
	}, nil
}

func (w *fakeTensorWorker) addManagedSession(sid, device string, tensors map[uint64]fakeTensor) {
	w.mu.Lock()
	defer w.mu.Unlock()
	copied := make(map[uint64]fakeTensor, len(tensors))
	var maxH uint64
	for h, t := range tensors {
		copied[h] = t
		maxH = max(maxH, h)
	}
	w.sessions[sid] = &fakeWorkerSession{device: device, managed: true, nextHandle: maxH, tensors: copied}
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

func (w *fakeTensorWorker) RunOps(_ context.Context, req *pb.RunOpsRequest) (*pb.RunOpsResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("RunOps"); err != nil {
		return nil, err
	}
	sess, ok := w.sessions[req.GetSessionId()]
	if !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	results := make([]*pb.OpResult, 0, len(req.GetOps()))
	for i, op := range req.GetOps() {
		for _, h := range op.GetFreeHandles() {
			delete(sess.tensors, h)
		}
		if op.GetOp() != "aten.add.Tensor" || len(op.GetArgs()) != 2 {
			return nil, status.Errorf(codes.InvalidArgument, "op[%d] (%s): unsupported fake op", i, op.GetOp())
		}
		a, okA := sess.tensors[op.GetArgs()[0].GetTensorHandle()]
		b, okB := sess.tensors[op.GetArgs()[1].GetTensorHandle()]
		if !okA || !okB {
			return nil, status.Errorf(codes.NotFound, "op[%d] (%s): input tensor handle not found", i, op.GetOp())
		}
		aVals := decodeFloat32Slice(a.data)
		bVals := decodeFloat32Slice(b.data)
		outVals := make([]float32, len(aVals))
		for j := range outVals {
			outVals[j] = aVals[j] + bVals[j]
		}
		var h uint64
		if len(op.GetOutputHandles()) > 0 {
			if len(op.GetOutputHandles()) != 1 {
				return nil, status.Errorf(codes.InvalidArgument, "op[%d] (%s): arity mismatch", i, op.GetOp())
			}
			h = op.GetOutputHandles()[0]
			if _, exists := sess.tensors[h]; exists {
				return nil, status.Errorf(codes.InvalidArgument, "op[%d] (%s): output handle %d already exists", i, op.GetOp(), h)
			}
		} else {
			sess.nextHandle++
			h = sess.nextHandle
		}
		sess.tensors[h] = fakeTensor{
			shape: append([]int64(nil), a.shape...),
			dtype: a.dtype,
			data:  encodeFloat32Slice(outVals),
		}
		results = append(results, &pb.OpResult{
			Kind: &pb.OpResult_Tensor{
				Tensor: &pb.TensorMeta{Handle: h, Shape: a.shape, Dtype: a.dtype},
			},
		})
	}
	for _, h := range req.GetFreeHandles() {
		delete(sess.tensors, h)
	}
	return &pb.RunOpsResponse{Results: results}, nil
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
	w.freeTensorCalls = append(w.freeTensorCalls, proto.CloneOf(req))
	var freed uint64
	for _, h := range req.GetHandles() {
		if _, exists := sess.tensors[h]; exists {
			delete(sess.tensors, h)
			freed++
		}
	}
	return &pb.FreeTensorsResponse{FreedCount: freed}, nil
}

func (w *fakeTensorWorker) Sync(_ context.Context, req *pb.SyncRequest) (*pb.SyncResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("Sync"); err != nil {
		return nil, err
	}
	if _, ok := w.sessions[req.GetSessionId()]; !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	var waitCopy *bool
	if req.Wait != nil {
		v := *req.Wait
		waitCopy = &v
	}
	w.syncWaits = append(w.syncWaits, waitCopy)
	return &pb.SyncResponse{}, nil
}

func (w *fakeTensorWorker) TensorStream(stream grpc.BidiStreamingServer[pb.StreamRequest, pb.StreamResponse]) error {
	const clientHandleMin = uint64(1) << 63
	sendErr := func(frameIdx, reqID uint64, code codes.Code, msg string) error {
		return stream.Send(&pb.StreamResponse{
			Frame: &pb.StreamResponse_ErrorReply{
				ErrorReply: &pb.StreamErrorReply{
					RequestId:  reqID,
					FrameIndex: frameIdx,
					Code:       int32(code),
					Message:    msg,
				},
			},
		})
	}

	first, err := stream.Recv()
	if errors.Is(err, io.EOF) {
		return nil
	}
	if err != nil {
		return err
	}
	open := first.GetOpenStream()
	if open == nil {
		return sendErr(0, 0, codes.InvalidArgument, "first TensorStream frame must be open_stream")
	}
	sid := open.GetSessionId()
	w.mu.Lock()
	if recErr := w.recordCallLocked("TensorStream"); recErr != nil {
		w.mu.Unlock()
		return recErr
	}
	sess, ok := w.sessions[sid]
	if !ok {
		w.mu.Unlock()
		return sendErr(0, 0, codes.NotFound, fmt.Sprintf("session %q not found", sid))
	}
	device := sess.device
	w.mu.Unlock()

	if err := stream.Send(&pb.StreamResponse{
		Frame: &pb.StreamResponse_StreamOpened{
			StreamOpened: &pb.StreamOpened{SessionId: sid, Device: device},
		},
	}); err != nil {
		return err
	}

	interned := make(map[uint32]string)
	runFakeOp := func(sess *fakeWorkerSession, op *pb.StreamRunOp) (codes.Code, string) {
		var opName string
		switch tgt := op.GetTarget().(type) {
		case *pb.StreamRunOp_OpId:
			name, exists := interned[tgt.OpId]
			if !exists {
				return codes.InvalidArgument, fmt.Sprintf("unknown interned op_id %d", tgt.OpId)
			}
			opName = name
		case *pb.StreamRunOp_Op:
			opName = tgt.Op
		default:
			return codes.InvalidArgument, "StreamRunOp requires op_id or op"
		}
		for _, h := range op.GetFreeHandles() {
			delete(sess.tensors, h)
		}
		if opName != "aten.add.Tensor" {
			return codes.InvalidArgument, fmt.Sprintf("unsupported fake op %q", opName)
		}
		if len(op.GetArgs()) != 2 {
			return codes.InvalidArgument, "aten.add.Tensor requires 2 args"
		}
		a, okA := sess.tensors[op.GetArgs()[0].GetTensorHandle()]
		b, okB := sess.tensors[op.GetArgs()[1].GetTensorHandle()]
		if !okA || !okB {
			return codes.NotFound, "input tensor handle not found"
		}
		aVals := decodeFloat32Slice(a.data)
		bVals := decodeFloat32Slice(b.data)
		outVals := make([]float32, len(aVals))
		for i := range outVals {
			outVals[i] = aVals[i] + bVals[i]
		}
		if len(op.GetOutputHandles()) == 0 {
			return codes.OK, ""
		}
		if len(op.GetOutputHandles()) != 1 {
			return codes.InvalidArgument, "expected 1 output handle"
		}
		h := op.GetOutputHandles()[0]
		if h < clientHandleMin {
			return codes.InvalidArgument, fmt.Sprintf("output handle %d must be >= 2^63", h)
		}
		if _, exists := sess.tensors[h]; exists {
			return codes.InvalidArgument, fmt.Sprintf("output handle %d already exists", h)
		}
		sess.tensors[h] = fakeTensor{
			shape: append([]int64(nil), a.shape...),
			dtype: a.dtype,
			data:  encodeFloat32Slice(outVals),
		}
		return codes.OK, ""
	}

	for frameIdx := uint64(1); ; frameIdx++ {
		req, recvErr := stream.Recv()
		if errors.Is(recvErr, io.EOF) {
			return nil
		}
		if recvErr != nil {
			return recvErr
		}
		switch f := req.GetFrame().(type) {
		case *pb.StreamRequest_OpenStream:
			return sendErr(frameIdx, 0, codes.InvalidArgument, "open_stream may only be sent as the first frame")
		case *pb.StreamRequest_InternOp:
			if f.InternOp.GetOpId() == 0 || f.InternOp.GetOpName() == "" {
				return sendErr(frameIdx, 0, codes.InvalidArgument, "invalid intern_op")
			}
			interned[f.InternOp.GetOpId()] = f.InternOp.GetOpName()
		case *pb.StreamRequest_PutTensor:
			h := f.PutTensor.GetHandle()
			if h < clientHandleMin {
				return sendErr(frameIdx, 0, codes.InvalidArgument, fmt.Sprintf("handle %d must be >= 2^63", h))
			}
			w.mu.Lock()
			sess, ok := w.sessions[sid]
			if !ok {
				w.mu.Unlock()
				return sendErr(frameIdx, 0, codes.NotFound, fmt.Sprintf("session %q not found", sid))
			}
			if _, exists := sess.tensors[h]; exists {
				w.mu.Unlock()
				return sendErr(frameIdx, 0, codes.InvalidArgument, fmt.Sprintf("handle %d already exists", h))
			}
			sess.tensors[h] = fakeTensor{
				shape: append([]int64(nil), f.PutTensor.GetShape()...),
				dtype: f.PutTensor.GetDtype(),
				data:  append([]byte(nil), f.PutTensor.GetData()...),
			}
			w.mu.Unlock()
		case *pb.StreamRequest_RunOp:
			w.mu.Lock()
			sess, ok := w.sessions[sid]
			if !ok {
				w.mu.Unlock()
				return sendErr(frameIdx, 0, codes.NotFound, fmt.Sprintf("session %q not found", sid))
			}
			code, msg := runFakeOp(sess, f.RunOp)
			w.mu.Unlock()
			if code != codes.OK {
				return sendErr(frameIdx, 0, code, msg)
			}
		case *pb.StreamRequest_RunOpsBatch:
			w.mu.Lock()
			sess, ok := w.sessions[sid]
			if !ok {
				w.mu.Unlock()
				return sendErr(frameIdx, 0, codes.NotFound, fmt.Sprintf("session %q not found", sid))
			}
			var failCode codes.Code
			var failMsg string
			for _, op := range f.RunOpsBatch.GetOps() {
				if c, m := runFakeOp(sess, op); c != codes.OK {
					failCode, failMsg = c, m
					break
				}
			}
			if failCode == codes.OK {
				for _, h := range f.RunOpsBatch.GetFreeHandles() {
					delete(sess.tensors, h)
				}
			}
			w.mu.Unlock()
			if failCode != codes.OK {
				return sendErr(frameIdx, 0, failCode, failMsg)
			}
		case *pb.StreamRequest_FreeHandles:
			w.mu.Lock()
			sess, ok := w.sessions[sid]
			if !ok {
				w.mu.Unlock()
				return sendErr(frameIdx, 0, codes.NotFound, fmt.Sprintf("session %q not found", sid))
			}
			for _, h := range f.FreeHandles.GetHandles() {
				delete(sess.tensors, h)
			}
			w.mu.Unlock()
		case *pb.StreamRequest_GetTensor:
			reqID := f.GetTensor.GetRequestId()
			w.mu.Lock()
			sess, ok := w.sessions[sid]
			if !ok {
				w.mu.Unlock()
				return sendErr(frameIdx, reqID, codes.NotFound, fmt.Sprintf("session %q not found", sid))
			}
			t, exists := sess.tensors[f.GetTensor.GetHandle()]
			w.mu.Unlock()
			if !exists {
				return sendErr(frameIdx, reqID, codes.NotFound, fmt.Sprintf("tensor handle %d not found", f.GetTensor.GetHandle()))
			}
			if err := stream.Send(&pb.StreamResponse{
				Frame: &pb.StreamResponse_GetTensorReply{
					GetTensorReply: &pb.StreamGetTensorReply{
						RequestId: reqID,
						Tensor: &pb.TensorMeta{
							Handle: f.GetTensor.GetHandle(),
							Shape:  t.shape,
							Dtype:  t.dtype,
						},
						Data: t.data,
					},
				},
			}); err != nil {
				return err
			}
		case *pb.StreamRequest_Sync:
			reqID := f.Sync.GetRequestId()
			w.mu.Lock()
			if _, ok := w.sessions[sid]; !ok {
				w.mu.Unlock()
				return sendErr(frameIdx, reqID, codes.NotFound, fmt.Sprintf("session %q not found", sid))
			}
			var waitCopy *bool
			if f.Sync.Wait != nil {
				v := *f.Sync.Wait
				waitCopy = &v
			}
			w.syncWaits = append(w.syncWaits, waitCopy)
			w.mu.Unlock()
			if err := stream.Send(&pb.StreamResponse{
				Frame: &pb.StreamResponse_SyncReply{
					SyncReply: &pb.StreamSyncReply{RequestId: reqID},
				},
			}); err != nil {
				return err
			}
		default:
			return sendErr(frameIdx, 0, codes.InvalidArgument, "unsupported stream frame")
		}
	}
}

func (w *fakeTensorWorker) DefineFunction(_ context.Context, req *pb.DefineFunctionRequest) (*pb.DefineFunctionResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("DefineFunction"); err != nil {
		return nil, err
	}
	if _, ok := w.sessions[req.GetSessionId()]; !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	w.definedReqs = append(w.definedReqs, proto.CloneOf(req))
	return &pb.DefineFunctionResponse{}, nil
}

func (w *fakeTensorWorker) LoadCompiledFunction(_ context.Context, req *pb.LoadCompiledFunctionRequest) (*pb.LoadCompiledFunctionResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("LoadCompiledFunction"); err != nil {
		return nil, err
	}
	if _, ok := w.sessions[req.GetSessionId()]; !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	name := req.GetName()
	if name == "" {
		name = req.GetPackageKey()
	}
	return &pb.LoadCompiledFunctionResponse{
		Handle:     1,
		Name:       name,
		NumInputs:  2,
		NumOutputs: 1,
	}, nil
}

func (w *fakeTensorWorker) CallFunction(_ context.Context, req *pb.CallFunctionRequest) (*pb.CallFunctionResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("CallFunction"); err != nil {
		return nil, err
	}
	if _, ok := w.sessions[req.GetSessionId()]; !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	return nil, status.Errorf(codes.NotFound, "function handle %d not found", req.GetHandle())
}

func (w *fakeTensorWorker) CallFunctionLoop(_ context.Context, req *pb.CallFunctionLoopRequest) (*pb.CallFunctionLoopResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("CallFunctionLoop"); err != nil {
		return nil, err
	}
	sess, ok := w.sessions[req.GetSessionId()]
	if !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	w.callLoopCalls = append(w.callLoopCalls, proto.CloneOf(req))
	sess.nextHandle++
	outHandle := sess.nextHandle
	sess.tensors[outHandle] = fakeTensor{shape: []int64{1}, dtype: "float32"}
	collected := make([]*pb.TensorMeta, 0, len(req.GetCollectOutputIndices()))
	for range req.GetCollectOutputIndices() {
		sess.nextHandle++
		ch := sess.nextHandle
		sess.tensors[ch] = fakeTensor{shape: []int64{int64(req.GetMaxIterations()), 1}, dtype: "float32"}
		collected = append(collected, &pb.TensorMeta{
			Handle: ch,
			Shape:  []int64{int64(req.GetMaxIterations()), 1},
			Dtype:  "float32",
		})
	}
	return &pb.CallFunctionLoopResponse{
		IterationsRun: req.GetMaxIterations(),
		Outputs: []*pb.TensorMeta{{
			Handle: outHandle,
			Shape:  []int64{1},
			Dtype:  "float32",
		}},
		CollectedOutputs: collected,
	}, nil
}

func (w *fakeTensorWorker) FreeFunctions(_ context.Context, req *pb.FreeFunctionsRequest) (*pb.FreeFunctionsResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("FreeFunctions"); err != nil {
		return nil, err
	}
	if _, ok := w.sessions[req.GetSessionId()]; !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	return &pb.FreeFunctionsResponse{}, nil
}

func (w *fakeTensorWorker) LoadModelWeights(_ context.Context, req *pb.LoadModelWeightsRequest) (*pb.LoadModelWeightsResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("LoadModelWeights"); err != nil {
		return nil, err
	}
	sess, ok := w.sessions[req.GetSessionId()]
	if !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	w.loadWeightsCalls = append(w.loadWeightsCalls, proto.CloneOf(req))
	allocHandle := func() uint64 {
		sess.nextHandle++
		sess.tensors[sess.nextHandle] = fakeTensor{shape: []int64{1}, dtype: "float32"}
		return sess.nextHandle
	}
	if w.onLoadWeights != nil {
		return w.onLoadWeights(req, allocHandle)
	}
	weights := make([]*pb.NamedTensorMeta, 0, len(req.GetBlobs()))
	for _, b := range req.GetBlobs() {
		h := allocHandle()
		weights = append(weights, &pb.NamedTensorMeta{
			Name: b.GetFilename(),
			Tensor: &pb.TensorMeta{
				Handle:   h,
				Shape:    []int64{1},
				Dtype:    "float32",
				ReadOnly: true,
			},
		})
	}
	return &pb.LoadModelWeightsResponse{Weights: weights}, nil
}

func (w *fakeTensorWorker) GetSessionStats(ctx context.Context, req *pb.GetSessionStatsRequest) (*pb.GetSessionStatsResponse, error) {
	w.mu.Lock()
	started := w.statsStarted
	block := w.statsBlock
	w.mu.Unlock()
	if started != nil {
		select {
		case started <- struct{}{}:
		default:
		}
	}
	if block != nil {
		select {
		case <-block:
		case <-ctx.Done():
			return nil, status.FromContextError(ctx.Err()).Err()
		}
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.recordCallLocked("GetSessionStats"); err != nil {
		return nil, err
	}
	if resp, ok := w.statsResp[req.GetSessionId()]; ok {
		return proto.CloneOf(resp), nil
	}
	sess, ok := w.sessions[req.GetSessionId()]
	if !ok {
		return nil, status.Errorf(codes.NotFound, "session %q not found", req.GetSessionId())
	}
	var totalBytes uint64
	for _, t := range sess.tensors {
		totalBytes += uint64(len(t.data))
	}
	return &pb.GetSessionStatsResponse{
		SessionId:   req.GetSessionId(),
		Device:      sess.device,
		LiveTensors: uint64(len(sess.tensors)),
		Tiers: []*pb.TierOccupancyInfo{
			{Tier: "device", HandleCount: uint64(len(sess.tensors)), Bytes: totalBytes},
		},
	}, nil
}

func buildTestSafetensors(t *testing.T, tensors map[string]struct {
	shape []int64
	vals  []float32
}) ([]byte, string) {
	t.Helper()
	type stEntry struct {
		Dtype       string  `json:"dtype"`
		Shape       []int64 `json:"shape"`
		DataOffsets [2]int  `json:"data_offsets"`
	}
	header := make(map[string]stEntry, len(tensors))
	var payload []byte
	for name, spec := range tensors {
		raw := encodeFloat32Slice(spec.vals)
		start := len(payload)
		payload = append(payload, raw...)
		header[name] = stEntry{
			Dtype:       "F32",
			Shape:       spec.shape,
			DataOffsets: [2]int{start, len(payload)},
		}
	}
	hdrBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshaling safetensors header: %v", err)
	}
	out := make([]byte, 8+len(hdrBytes)+len(payload))
	binary.LittleEndian.PutUint64(out[:8], uint64(len(hdrBytes)))
	copy(out[8:], hdrBytes)
	copy(out[8+len(hdrBytes):], payload)
	sum := sha256.Sum256(out)
	return out, hex.EncodeToString(sum[:])
}

func startFakeModelstoreForWeights(
	t *testing.T,
	manifests map[string]weightstore.Manifest,
	blobs map[string][]byte,
) *httptest.Server {
	t.Helper()
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/blobs/"):
			sha := strings.TrimPrefix(r.URL.Path, "/blobs/")
			mu.Lock()
			data, ok := blobs[sha]
			mu.Unlock()
			if !ok {
				http.NotFound(w, r)
				return
			}
			_, _ = w.Write(data)
		case strings.HasPrefix(r.URL.Path, "/v2/"):
			rest := strings.TrimPrefix(r.URL.Path, "/v2/")
			if idx := strings.Index(rest, "/blobs/uploads/"); idx >= 0 && r.Method == http.MethodPost {
				digest := r.URL.Query().Get("digest")
				sha := strings.TrimPrefix(digest, "sha256:")
				body, err := io.ReadAll(r.Body)
				if err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				sum := sha256.Sum256(body)
				if hex.EncodeToString(sum[:]) != sha {
					http.Error(w, "digest mismatch", http.StatusBadRequest)
					return
				}
				mu.Lock()
				blobs[sha] = body
				mu.Unlock()
				w.Header().Set("Docker-Content-Digest", digest)
				w.WriteHeader(http.StatusCreated)
				return
			}
			if idx := strings.Index(rest, "/manifests/"); idx >= 0 {
				repo := rest[:idx]
				tag := rest[idx+len("/manifests/"):]
				if r.Method == http.MethodPut {
					body, err := io.ReadAll(r.Body)
					if err != nil {
						http.Error(w, err.Error(), http.StatusBadRequest)
						return
					}
					var m weightstore.Manifest
					if err := json.Unmarshal(body, &m); err != nil {
						http.Error(w, err.Error(), http.StatusBadRequest)
						return
					}
					mu.Lock()
					for _, l := range m.Layers {
						sha := strings.TrimPrefix(l.Digest, "sha256:")
						if _, ok := blobs[sha]; !ok {
							mu.Unlock()
							http.Error(w, "missing blob "+l.Digest, http.StatusBadRequest)
							return
						}
					}
					manifests[repo+":"+tag] = m
					mu.Unlock()
					sum := sha256.Sum256(body)
					w.Header().Set("Docker-Content-Digest", "sha256:"+hex.EncodeToString(sum[:]))
					w.WriteHeader(http.StatusCreated)
					return
				}
				mu.Lock()
				m, ok := manifests[repo+":"+tag]
				mu.Unlock()
				if !ok {
					http.NotFound(w, r)
					return
				}
				w.Header().Set("Content-Type", "application/vnd.oci.image.manifest.v1+json")
				if r.Method == http.MethodHead {
					w.WriteHeader(http.StatusOK)
					return
				}
				_ = json.NewEncoder(w).Encode(m)
				return
			}
			if idx := strings.Index(rest, "/blobs/"); idx >= 0 {
				digest := rest[idx+len("/blobs/"):]
				sha := strings.TrimPrefix(digest, "sha256:")
				mu.Lock()
				data, ok := blobs[sha]
				mu.Unlock()
				if !ok {
					http.NotFound(w, r)
					return
				}
				if r.Method == http.MethodHead {
					w.WriteHeader(http.StatusOK)
					return
				}
				_, _ = w.Write(data)
				return
			}
			http.NotFound(w, r)
		case strings.Contains(r.URL.Path, "/resolve/"):
			trimmed := strings.TrimPrefix(r.URL.Path, "/")
			idx := strings.Index(trimmed, "/resolve/")
			repo := trimmed[:idx]
			rest := trimmed[idx+len("/resolve/"):]
			slash := strings.Index(rest, "/")
			if slash <= 0 {
				http.NotFound(w, r)
				return
			}
			tag := rest[:slash]
			title := rest[slash+1:]
			m, ok := manifests[repo+":"+tag]
			if !ok {
				http.NotFound(w, r)
				return
			}
			for _, layer := range m.Layers {
				if layer.Annotations["org.opencontainers.image.title"] == title {
					sha := strings.TrimPrefix(layer.Digest, "sha256:")
					if data, ok := blobs[sha]; ok {
						_, _ = w.Write(data)
						return
					}
				}
			}
			http.NotFound(w, r)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestSaveModelWeights_RouterValidation(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)

	agentSrv := &fakeAgent{endpoint: workerAddr}
	agentAddr := startAgent(t, agentSrv)

	sha := strings.Repeat("a", 64)
	storeSrv := startFakeModelstoreForWeights(t, map[string]weightstore.Manifest{
		"org/base-dir:main": {
			SchemaVersion: 2,
			Layers: []weightstore.Layer{
				{Digest: "sha256:" + sha, Size: 4, Annotations: map[string]string{weightstore.AnnotationTitle: "dir"}},
			},
		},
		"org/base-neg:main": {
			SchemaVersion: 2,
			Layers: []weightstore.Layer{
				{Digest: "sha256:" + sha, Size: -1, Annotations: map[string]string{weightstore.AnnotationTitle: "config.json"}},
			},
		},
	}, map[string][]byte{sha: []byte("data")})
	routerSrv := NewServer(nil, "", "", "")
	routerSrv.UseLocalAgent(agentAddr)
	client := startRouterGRPC(t, routerSrv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()
	validTensor := []*pb.NamedTensorHandle{{Name: "w", Handle: 1}}

	// Without weightStore configured, router rejects SaveModelWeights with FailedPrecondition.
	if _, err := client.SaveModelWeights(ctx, &pb.SaveModelWeightsRequest{
		SessionId: sid, Artifact: "org/model:main", Tensors: validTensor,
	}); status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("without store code = %v, want FailedPrecondition", status.Code(err))
	}

	routerSrv.UseWeightStore(weightstore.New(storeSrv.URL))
	if _, err := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
		SessionId: sid, Artifact: "Invalid!!Repo:main",
	}); status.Code(err) != codes.InvalidArgument {
		t.Fatalf("LoadModelWeights invalid repo code = %v, want InvalidArgument", status.Code(err))
	}
	cases := []struct {
		name string
		req  *pb.SaveModelWeightsRequest
		want codes.Code
	}{
		{"internal repo", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "vxpu-artifacts/org/m:v1", Tensors: validTensor}, codes.InvalidArgument},
		{"empty tensors", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1"}, codes.InvalidArgument},
		{"bad weights filename", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, WeightsFilename: "../evil.safetensors"}, codes.InvalidArgument},
		{"reserved manifest.json file", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, Files: []*pb.ArtifactFile{{Path: "manifest.json", Data: []byte("{}")}}}, codes.InvalidArgument},
		{"reserved safetensors file", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, Files: []*pb.ArtifactFile{{Path: "extra.safetensors", Data: []byte("x")}}}, codes.InvalidArgument},
		{"reserved safetensors index file", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, Files: []*pb.ArtifactFile{{Path: "model.safetensors.index.json", Data: []byte("{}")}}}, codes.InvalidArgument},
		{"reserved hub annotation prefix", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, Annotations: []*pb.ArtifactAnnotation{{Key: "vnd.gke-labs.huggingface.custom", Value: "abc"}}}, codes.InvalidArgument},
		{"invalid base tag with slash", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, BaseArtifact: "org/model:x/tags/list"}, codes.InvalidArgument},
		{"missing base artifact", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, BaseArtifact: "org/missing:main"}, codes.NotFound},
		{"weights prefix clashes with file", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, WeightsFilename: "adapter/adapter_model.safetensors", Files: []*pb.ArtifactFile{{Path: "adapter", Data: []byte("x")}}}, codes.InvalidArgument},
		{"file prefix clashes with nested file", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, Files: []*pb.ArtifactFile{{Path: "dir", Data: []byte("x")}, {Path: "dir-other", Data: []byte("y")}, {Path: "dir/file.json", Data: []byte("{}")}}}, codes.InvalidArgument},
		{"inherited layer clashes with nested file", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, BaseArtifact: "org/base-dir:main", Files: []*pb.ArtifactFile{{Path: "dir/file.json", Data: []byte("{}")}}}, codes.InvalidArgument},
		{"negative inherited layer size", &pb.SaveModelWeightsRequest{SessionId: sid, Artifact: "org/m:v1", Tensors: validTensor, BaseArtifact: "org/base-neg:main"}, codes.FailedPrecondition},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := client.SaveModelWeights(ctx, tc.req); status.Code(err) != tc.want {
				t.Fatalf("code = %v, want %v (err=%v)", status.Code(err), tc.want, err)
			}
		})
	}
}

func TestResolveModelWeightBlobs(t *testing.T) {
	ctx := t.Context()
	sha1, sha2, shaExtra := strings.Repeat("1", 64), strings.Repeat("2", 64), strings.Repeat("3", 64)

	idxBody := []byte(`{"weight_map":{"layer0.w":"model-00001-of-00002.safetensors","layer1.w":"model-00002-of-00002.safetensors"}}`)
	idxSum := sha256.Sum256(idxBody)
	idxSha := hex.EncodeToString(idxSum[:])

	vxpuBody := []byte(fmt.Sprintf(
		`{"format":"vxpu-manifest/v1alpha1","files":{%q:{"name":"weights.safetensors"},%q:{"name":"weights.safetensors"}},"tensors":{"embed.weight":{"file_sha256":%q},"head.weight":{"file_sha256":%q}}}`,
		sha1, sha2, sha1, sha2,
	))
	vxpuSum := sha256.Sum256(vxpuBody)
	vxpuSha := hex.EncodeToString(vxpuSum[:])

	storeSrv := startFakeModelstoreForWeights(t, map[string]weightstore.Manifest{
		"org/sharded:main": {
			SchemaVersion: 2,
			Layers: []weightstore.Layer{
				{Digest: "sha256:" + sha2, Annotations: map[string]string{"org.opencontainers.image.title": "model-00002-of-00002.safetensors"}},
				{Digest: "sha256:" + sha1, Annotations: map[string]string{"org.opencontainers.image.title": "model-00001-of-00002.safetensors"}},
				{Digest: "sha256:" + shaExtra, Annotations: map[string]string{"org.opencontainers.image.title": "original/consolidated.00.safetensors"}},
				{Digest: "sha256:" + idxSha, Annotations: map[string]string{"org.opencontainers.image.title": "model.safetensors.index.json"}},
			},
		},
		"vxpu-artifacts/org/compiled:v1": {
			SchemaVersion: 2,
			Layers: []weightstore.Layer{
				{Digest: "sha256:" + vxpuSha, Annotations: map[string]string{"org.opencontainers.image.title": "manifest.json"}},
			},
		},
	}, map[string][]byte{idxSha: idxBody, vxpuSha: vxpuBody})

	srv := NewServer(nil, "", "", "")
	srv.UseWeightStore(weightstore.New(storeSrv.URL))

	for _, tc := range []struct {
		name        string
		repo, tag   string
		tensorNames []string
		wantSHAs    []string
		wantCode    codes.Code
	}{
		{"sharded full skips unindexed", "org/sharded", "main", nil, []string{sha1, sha2}, codes.OK},
		{"sharded narrowed", "org/sharded", "main", []string{"layer1.w"}, []string{sha2}, codes.OK},
		{"sharded missing tensor", "org/sharded", "main", []string{"missing"}, nil, codes.NotFound},
		{"vxpu full keyed by sha", "vxpu-artifacts/org/compiled", "v1", nil, []string{sha1, sha2}, codes.OK},
		{"vxpu narrowed", "vxpu-artifacts/org/compiled", "v1", []string{"embed.weight"}, []string{sha1}, codes.OK},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resolved, _, err := srv.resolveModelWeightBlobs(ctx, tc.repo+":"+tc.tag, tc.repo, tc.tag, tc.tensorNames, nil)
			if status.Code(err) != tc.wantCode {
				t.Fatalf("code = %v, want %v (err=%v)", status.Code(err), tc.wantCode, err)
			}
			if tc.wantCode != codes.OK {
				return
			}
			got := make([]string, len(resolved.blobs))
			for i, b := range resolved.blobs {
				got[i] = b.blob.GetSha256()
			}
			if strings.Join(got, ",") != strings.Join(tc.wantSHAs, ",") {
				t.Fatalf("blobs = %v, want %v", got, tc.wantSHAs)
			}
			if len(tc.tensorNames) > 0 {
				if !resolved.hasTensorMap {
					t.Fatalf("hasTensorMap = false, want true for indexed filtered load")
				}
				if strings.Join(resolved.blobs[0].tensorNames, ",") != strings.Join(tc.tensorNames, ",") {
					t.Fatalf("blob[0].tensorNames = %v, want %v", resolved.blobs[0].tensorNames, tc.tensorNames)
				}
			}
		})
	}
}

func TestLoadModelWeights_HubRefAndAutoImport(t *testing.T) {
	ctx := t.Context()
	shaCached, shaImported := strings.Repeat("a", 64), strings.Repeat("b", 64)
	weightsManifest := func(sha string) weightstore.Manifest {
		return weightstore.Manifest{
			SchemaVersion: 2,
			Layers: []weightstore.Layer{{
				Digest:      "sha256:" + sha,
				Annotations: map[string]string{weightstore.AnnotationTitle: "model.safetensors"},
			}},
		}
	}

	type importReq struct {
		Repo     string `json:"repo"`
		Revision string `json:"revision"`
	}
	var (
		mu          sync.Mutex
		importCalls []importReq
		statusCalls = map[string]int{}
		manifests   = map[string]weightstore.Manifest{
			"qwen/qwen2.5-0.5b-instruct:main": weightsManifest(shaCached),
		}
		importSteps = map[string][]weightstore.ModelStatus{
			"qwen/qwen2.5-1.5b-instruct": {{Phase: "Importing"}, {Phase: "Ready"}},
			"qwen/private-model":         {{Phase: "Importing"}, {Phase: "Failed", Message: "401 Unauthorized"}},
			"qwen/slow-model":            {{Phase: "Importing"}},
		}
	)

	storeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/models/import":
			var req importReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			importCalls = append(importCalls, req)
			mu.Unlock()
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]string{"name": weightstore.RepositoryName(req.Repo)}})
		case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/models/"):
			name := strings.TrimPrefix(r.URL.Path, "/models/")
			mu.Lock()
			steps := importSteps[name]
			idx := min(statusCalls[name], max(len(steps)-1, 0))
			statusCalls[name]++
			var st weightstore.ModelStatus
			if len(steps) > 0 {
				st = steps[idx]
			}
			if st.Phase == "Ready" && name == "qwen/qwen2.5-1.5b-instruct" {
				manifests[name+":main"] = weightsManifest(shaImported)
			}
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{"status": st})
		case strings.HasPrefix(r.URL.Path, "/v2/"):
			if repo, tag, ok := strings.Cut(strings.TrimPrefix(r.URL.Path, "/v2/"), "/manifests/"); ok {
				mu.Lock()
				m, found := manifests[repo+":"+tag]
				mu.Unlock()
				if found {
					w.Header().Set("Content-Type", "application/vnd.oci.image.manifest.v1+json")
					_ = json.NewEncoder(w).Encode(m)
					return
				}
			}
			http.NotFound(w, r)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(storeSrv.Close)

	worker := newFakeTensorWorker()
	agentSrv := &fakeAgent{endpoint: startFakeWorkerServer(t, worker)}
	routerSrv := NewServer(nil, "", "", "")
	routerSrv.weightImportPoll = 10 * time.Millisecond
	routerSrv.UseLocalAgent(startAgent(t, agentSrv))
	routerSrv.UseWeightStore(weightstore.New(storeSrv.URL))
	client := startRouterGRPC(t, routerSrv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()

	// 1. Bare Hub model ID defaults to :main and uses the cached manifest with zero ImportRepo calls.
	resp, err := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{SessionId: sid, Artifact: "Qwen/Qwen2.5-0.5B-Instruct"})
	if err != nil || len(resp.GetWeights()) != 1 {
		t.Fatalf("LoadModelWeights(cached bare ref) = (%+v, %v)", resp, err)
	}
	mu.Lock()
	if len(importCalls) != 0 {
		t.Fatalf("cached bare ref triggered %d ImportRepo calls, want 0", len(importCalls))
	}
	mu.Unlock()

	// 2. Missing Hub repo triggers ImportRepo, polls Importing -> Ready, stages blobs, and loads weights.
	resp, err = client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{SessionId: sid, Artifact: "Qwen/Qwen2.5-1.5B-Instruct"})
	if err != nil || len(resp.GetWeights()) != 1 {
		t.Fatalf("LoadModelWeights(auto-import) = (%+v, %v)", resp, err)
	}
	mu.Lock()
	if len(importCalls) != 1 || importCalls[0] != (importReq{Repo: "Qwen/Qwen2.5-1.5B-Instruct", Revision: "main"}) || statusCalls["qwen/qwen2.5-1.5b-instruct"] < 2 {
		t.Fatalf("importCalls=%+v polls=%d, want 1 import and >=2 polls", importCalls, statusCalls["qwen/qwen2.5-1.5b-instruct"])
	}
	mu.Unlock()
	agentSrv.mu.Lock()
	if len(agentSrv.stageBlobCalls) != 2 || agentSrv.stageBlobCalls[0].GetNames()[0] != shaCached || agentSrv.stageBlobCalls[1].GetNames()[0] != shaImported {
		t.Fatalf("StageBlobs calls = %+v, want [%s], [%s]", agentSrv.stageBlobCalls, shaCached, shaImported)
	}
	agentSrv.mu.Unlock()
	worker.mu.Lock()
	if len(worker.loadWeightsCalls) != 2 || worker.loadWeightsCalls[1].GetBlobs()[0].GetSha256() != shaImported {
		t.Fatalf("worker LoadModelWeights calls = %+v, want second blob %s", worker.loadWeightsCalls, shaImported)
	}
	worker.mu.Unlock()

	// 3. Missing local/ artifacts return NotFound without calling ImportRepo.
	for _, ref := range []string{"local/missing-lora:main", "local/missing-lora"} {
		if _, err := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{SessionId: sid, Artifact: ref}); status.Code(err) != codes.NotFound {
			t.Fatalf("LoadModelWeights(%q) code = %v, want NotFound", ref, status.Code(err))
		}
	}
	mu.Lock()
	if len(importCalls) != 1 {
		t.Fatalf("missing local/ artifacts triggered ImportRepo: %+v", importCalls)
	}
	mu.Unlock()

	// 4. Failed modelstore import returns an error carrying the failure message.
	if _, err := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{SessionId: sid, Artifact: "Qwen/Private-Model"}); status.Code(err) != codes.Unavailable || !strings.Contains(err.Error(), "401 Unauthorized") {
		t.Fatalf("LoadModelWeights(failed import) = %v, want Unavailable containing 401 Unauthorized", err)
	}

	// 5. Context deadline cancels polling an in-progress import.
	shortCtx, cancel := context.WithTimeout(ctx, 50*time.Millisecond)
	defer cancel()
	if _, err := client.LoadModelWeights(shortCtx, &pb.LoadModelWeightsRequest{SessionId: sid, Artifact: "Qwen/Slow-Model"}); status.Code(err) != codes.DeadlineExceeded {
		t.Fatalf("LoadModelWeights(timeout) code = %v, want DeadlineExceeded", status.Code(err))
	}

	// 6. Invalid, malformed, and whitespace-containing refs return InvalidArgument.
	for _, bad := range []string{"", "   ", " Qwen/Qwen2.5", "Qwen/Qwen 2.5", ":main", "org/model:", "a:b:c", "/local/path", "Invalid!!Repo"} {
		if _, err := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{SessionId: sid, Artifact: bad}); status.Code(err) != codes.InvalidArgument {
			t.Fatalf("LoadModelWeights(%q) code = %v, want InvalidArgument", bad, status.Code(err))
		}
	}
}

func TestLoadModelWeights_CrossRevisionImportRace(t *testing.T) {
	ctx := t.Context()
	shaRev1 := strings.Repeat("c", 64)
	rev1Manifest := weightstore.Manifest{
		SchemaVersion: 2,
		Layers: []weightstore.Layer{{
			Digest:      "sha256:" + shaRev1,
			Annotations: map[string]string{weightstore.AnnotationTitle: "model.safetensors"},
		}},
	}

	var (
		mu        sync.Mutex
		polls     int
		manifests = map[string]weightstore.Manifest{}
		steps     = []weightstore.ModelStatus{
			{Phase: "Importing", Revision: "rev1"},
			{Phase: "Failed", Revision: "rev2", Message: "404 rev2 not found"},
		}
	)
	storeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/models/import":
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]string{"name": "org/model"}})
		case r.Method == http.MethodGet && r.URL.Path == "/models/org/model":
			mu.Lock()
			idx := min(polls, len(steps)-1)
			polls++
			st := steps[idx]
			if idx == 1 {
				// rev1 finished writing its manifest just before rev2 overwrote the status slot.
				manifests["org/model:rev1"] = rev1Manifest
			}
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{"status": st})
		case strings.HasPrefix(r.URL.Path, "/v2/"):
			if repo, tag, ok := strings.Cut(strings.TrimPrefix(r.URL.Path, "/v2/"), "/manifests/"); ok {
				mu.Lock()
				m, found := manifests[repo+":"+tag]
				mu.Unlock()
				if found {
					w.Header().Set("Content-Type", "application/vnd.oci.image.manifest.v1+json")
					_ = json.NewEncoder(w).Encode(m)
					return
				}
			}
			http.NotFound(w, r)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(storeSrv.Close)

	worker := newFakeTensorWorker()
	agentSrv := &fakeAgent{endpoint: startFakeWorkerServer(t, worker)}
	routerSrv := NewServer(nil, "", "", "")
	routerSrv.weightImportPoll = 10 * time.Millisecond
	routerSrv.UseLocalAgent(startAgent(t, agentSrv))
	routerSrv.UseWeightStore(weightstore.New(storeSrv.URL))
	client := startRouterGRPC(t, routerSrv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()

	// rev1 finishes and writes its manifest just before GET /models/org/model switches to rev2 (Failed).
	resp, err := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{SessionId: sid, Artifact: "org/model:rev1"})
	if err != nil || len(resp.GetWeights()) != 1 {
		t.Fatalf("LoadModelWeights(rev1 race) = (%+v, %v), want 1 loaded weight", resp, err)
	}
	agentSrv.mu.Lock()
	if len(agentSrv.stageBlobCalls) != 1 || agentSrv.stageBlobCalls[0].GetNames()[0] != shaRev1 {
		t.Fatalf("StageBlobs calls = %+v, want [%s]", agentSrv.stageBlobCalls, shaRev1)
	}
	agentSrv.mu.Unlock()

	// Superseded revision whose manifest never became available fails cleanly instead of blocking on rev2.
	mu.Lock()
	steps = []weightstore.ModelStatus{{Phase: "Importing", Revision: "rev2"}}
	polls = 0
	mu.Unlock()
	if _, err := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{SessionId: sid, Artifact: "org/model:rev-missing"}); status.Code(err) != codes.Unavailable || !strings.Contains(err.Error(), "superseded") {
		t.Fatalf("LoadModelWeights(superseded) = %v, want Unavailable mentioning superseded", err)
	}
}

func TestLoadModelWeights_SessionKeepAliveAndMidImportClose(t *testing.T) {
	ctx := t.Context()
	sha := strings.Repeat("d", 64)
	weightsManifest := weightstore.Manifest{
		SchemaVersion: 2,
		Layers: []weightstore.Layer{{
			Digest:      "sha256:" + sha,
			Annotations: map[string]string{weightstore.AnnotationTitle: "model.safetensors"},
		}},
	}

	var (
		mu              sync.Mutex
		manifests       = map[string]weightstore.Manifest{}
		importStart     time.Time
		keepAlivePruned bool
		closeImportHit  = make(chan struct{})
		releaseClose    = make(chan struct{})
		closeHitOnce    sync.Once
		routerSrv       *Server
	)
	storeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/models/import":
			var req struct {
				Repo string `json:"repo"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			name := weightstore.RepositoryName(req.Repo)
			mu.Lock()
			if name == "org/slow-keepalive" {
				importStart = time.Now()
			}
			mu.Unlock()
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]string{"name": name}})
		case r.Method == http.MethodGet && r.URL.Path == "/models/org/slow-keepalive":
			mu.Lock()
			elapsed := time.Since(importStart)
			mu.Unlock()
			if elapsed >= 150*time.Millisecond {
				// Run idle session pruning well past keepAlive; polling must have kept the session fresh.
				routerSrv.snapshotLiveWorkerSessionCounts("", 0)
				mu.Lock()
				keepAlivePruned = true
				manifests["org/slow-keepalive:main"] = weightsManifest
				mu.Unlock()
				_ = json.NewEncoder(w).Encode(map[string]any{"status": weightstore.ModelStatus{Phase: "Ready", Revision: "main"}})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"status": weightstore.ModelStatus{Phase: "Importing", Revision: "main"}})
		case r.Method == http.MethodGet && r.URL.Path == "/models/org/close-mid-import":
			closeHitOnce.Do(func() { close(closeImportHit) })
			select {
			case <-releaseClose:
				mu.Lock()
				manifests["org/close-mid-import:main"] = weightsManifest
				mu.Unlock()
				_ = json.NewEncoder(w).Encode(map[string]any{"status": weightstore.ModelStatus{Phase: "Ready", Revision: "main"}})
			case <-r.Context().Done():
			}
		case strings.HasPrefix(r.URL.Path, "/v2/"):
			if repo, tag, ok := strings.Cut(strings.TrimPrefix(r.URL.Path, "/v2/"), "/manifests/"); ok {
				mu.Lock()
				m, found := manifests[repo+":"+tag]
				mu.Unlock()
				if found {
					w.Header().Set("Content-Type", "application/vnd.oci.image.manifest.v1+json")
					_ = json.NewEncoder(w).Encode(m)
					return
				}
			}
			http.NotFound(w, r)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(storeSrv.Close)

	worker := newFakeTensorWorker()
	agentSrv := &fakeAgent{endpoint: startFakeWorkerServer(t, worker)}
	routerSrv = NewServer(nil, "", "", "")
	routerSrv.workerSessionKeepAlive = 100 * time.Millisecond
	routerSrv.weightImportPoll = 15 * time.Millisecond
	routerSrv.UseLocalAgent(startAgent(t, agentSrv))
	routerSrv.UseWeightStore(weightstore.New(storeSrv.URL))
	client := startRouterGRPC(t, routerSrv)

	// 1. Active import polling refreshes a short-keep-alive session so idle pruning does not evict it.
	sess1, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession(1): %v", err)
	}
	if _, err := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
		SessionId: sess1.GetSessionId(),
		Artifact:  "org/slow-keepalive",
	}); err != nil {
		t.Fatalf("LoadModelWeights(slow-keepalive): %v", err)
	}
	mu.Lock()
	pruned := keepAlivePruned
	mu.Unlock()
	if !pruned {
		t.Fatal("expected idle-session prune check to run during import")
	}
	if _, err := client.Sync(ctx, &pb.SyncRequest{SessionId: sess1.GetSessionId()}); err != nil {
		t.Fatalf("Sync after slow import failed (session evicted): %v", err)
	}

	// 2. Closing a session mid-import returns NotFound without staging blobs or calling the worker.
	sess2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession(2): %v", err)
	}
	errCh := make(chan error, 1)
	go func() {
		_, loadErr := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
			SessionId: sess2.GetSessionId(),
			Artifact:  "org/close-mid-import",
		})
		errCh <- loadErr
	}()
	<-closeImportHit
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sess2.GetSessionId()}); err != nil {
		t.Fatalf("CloseSession mid-import: %v", err)
	}
	close(releaseClose)
	if err := <-errCh; status.Code(err) != codes.NotFound {
		t.Fatalf("LoadModelWeights(closed mid-import) code = %v, want NotFound (err=%v)", status.Code(err), err)
	}
	agentSrv.mu.Lock()
	if len(agentSrv.stageBlobCalls) != 1 {
		t.Fatalf("StageBlobs calls = %d, want 1 (must not stage for closed session)", len(agentSrv.stageBlobCalls))
	}
	agentSrv.mu.Unlock()
	worker.mu.Lock()
	if len(worker.loadWeightsCalls) != 1 {
		t.Fatalf("worker LoadModelWeights calls = %d, want 1 (must not load for closed session)", len(worker.loadWeightsCalls))
	}
	worker.mu.Unlock()
}

type chunkedWeightsHarness struct {
	client pb.TensorWorkerClient
	sid    string
	router *Server
	agent  *fakeAgent
	worker *fakeTensorWorker
}

func newChunkedWeightsHarness(
	t *testing.T,
	storeURL string,
	configure func(*Server),
) *chunkedWeightsHarness {
	t.Helper()
	worker := newFakeTensorWorker()
	agentSrv := &fakeAgent{endpoint: startFakeWorkerServer(t, worker)}
	routerSrv := NewServer(nil, "", "", "")
	routerSrv.weightStageChunkSize = 2
	if configure != nil {
		configure(routerSrv)
	}
	routerSrv.UseLocalAgent(startAgent(t, agentSrv))
	routerSrv.UseWeightStore(weightstore.New(storeURL))
	client := startRouterGRPC(t, routerSrv)
	sess, err := client.CreateSession(t.Context(), &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	return &chunkedWeightsHarness{
		client: client,
		sid:    sess.GetSessionId(),
		router: routerSrv,
		agent:  agentSrv,
		worker: worker,
	}
}

func fakeReadOnlyWeight(name string, handle uint64) *pb.NamedTensorMeta {
	return &pb.NamedTensorMeta{
		Name:   name,
		Tensor: &pb.TensorMeta{Handle: handle, Shape: []int64{1}, Dtype: "float32", ReadOnly: true},
	}
}

func weightNames(weights []*pb.NamedTensorMeta) []string {
	out := make([]string, len(weights))
	for i, w := range weights {
		out[i] = w.GetName()
	}
	return out
}

func buildIndexedShardsManifest(t *testing.T, shas []string, shardTensors map[string][]string) (weightstore.Manifest, string, []byte) {
	t.Helper()
	weightMap := make(map[string]string)
	layers := make([]weightstore.Layer, 0, len(shas)+1)
	for i, sha := range shas {
		filename := fmt.Sprintf("model-%05d-of-%05d.safetensors", i+1, len(shas))
		layers = append(layers, weightstore.Layer{
			Digest:      "sha256:" + sha,
			Annotations: map[string]string{weightstore.AnnotationTitle: filename},
		})
		for _, name := range shardTensors[sha] {
			weightMap[name] = filename
		}
	}
	idxBody, err := json.Marshal(map[string]any{"weight_map": weightMap})
	if err != nil {
		t.Fatalf("marshal index: %v", err)
	}
	idxSum := sha256.Sum256(idxBody)
	idxSha := hex.EncodeToString(idxSum[:])
	layers = append(layers, weightstore.Layer{
		Digest:      "sha256:" + idxSha,
		Annotations: map[string]string{weightstore.AnnotationTitle: "model.safetensors.index.json"},
	})
	return weightstore.Manifest{SchemaVersion: 2, Layers: layers}, idxSha, idxBody
}

func TestLoadModelWeights_ChunkedShardsAndKeepAlive(t *testing.T) {
	ctx := t.Context()
	shas := []string{
		strings.Repeat("1", 64), strings.Repeat("2", 64), strings.Repeat("3", 64),
		strings.Repeat("4", 64), strings.Repeat("5", 64),
	}
	shardTensors := map[string][]string{
		shas[0]: {"z.weight", "m.weight"},
		shas[1]: {"d.weight"},
		shas[2]: {"c.weight"},
		shas[3]: {"b.weight"},
		shas[4]: {"a.weight"},
	}
	manifest, idxSha, idxBody := buildIndexedShardsManifest(t, shas, shardTensors)
	storeSrv := startFakeModelstoreForWeights(t, map[string]weightstore.Manifest{
		"org/sharded-5:main": manifest,
	}, map[string][]byte{idxSha: idxBody})

	var (
		mu     sync.Mutex
		now    = time.Date(2026, 12, 21, 12, 0, 0, 0, time.UTC)
		events []string
	)
	h := newChunkedWeightsHarness(t, storeSrv.URL, func(s *Server) {
		s.workerSessionKeepAlive = 30 * time.Second
		s.workerSessionNow = func() time.Time {
			mu.Lock()
			defer mu.Unlock()
			return now
		}
	})
	h.agent.onStageBlobs = func(_ context.Context, req *pb.StageBlobsRequest) error {
		mu.Lock()
		events = append(events, fmt.Sprintf("stage:%d", len(req.GetNames())))
		// Advance past half the keep-alive window per stage; without per-chunk touch the session expires.
		now = now.Add(20 * time.Second)
		mu.Unlock()
		return nil
	}
	h.worker.onLoadWeights = func(req *pb.LoadModelWeightsRequest, alloc func() uint64) (*pb.LoadModelWeightsResponse, error) {
		mu.Lock()
		events = append(events, fmt.Sprintf("load:%d", len(req.GetBlobs())))
		mu.Unlock()
		h.router.snapshotLiveWorkerSessionCounts("", 0)

		var weights []*pb.NamedTensorMeta
		for _, b := range req.GetBlobs() {
			for _, name := range shardTensors[b.GetSha256()] {
				weights = append(weights, fakeReadOnlyWeight(name, alloc()))
			}
		}
		return &pb.LoadModelWeightsResponse{Weights: weights}, nil
	}

	resp, err := h.client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
		SessionId: h.sid,
		Artifact:  "org/sharded-5:main",
	})
	if err != nil {
		t.Fatalf("LoadModelWeights: %v", err)
	}

	h.agent.mu.Lock()
	wantStageBatches := [][]string{{shas[0], shas[1]}, {shas[2], shas[3]}, {shas[4]}}
	if len(h.agent.stageBlobCalls) != len(wantStageBatches) {
		t.Fatalf("StageBlobs calls = %d, want %d", len(h.agent.stageBlobCalls), len(wantStageBatches))
	}
	for i, want := range wantStageBatches {
		got := h.agent.stageBlobCalls[i].GetNames()
		if len(got) > h.router.weightStageChunkSize {
			t.Fatalf("StageBlobs[%d] staged %d blobs, exceeds chunk size %d", i, len(got), h.router.weightStageChunkSize)
		}
		if strings.Join(got, ",") != strings.Join(want, ",") {
			t.Fatalf("StageBlobs[%d] = %v, want %v", i, got, want)
		}
	}
	h.agent.mu.Unlock()

	mu.Lock()
	gotEvents := strings.Join(events, ",")
	mu.Unlock()
	if gotEvents != "stage:2,load:2,stage:2,load:2,stage:1,load:1" {
		t.Fatalf("event order = %q, want stage:2,load:2,stage:2,load:2,stage:1,load:1", gotEvents)
	}
	if got := strings.Join(weightNames(resp.GetWeights()), ","); got != "a.weight,b.weight,c.weight,d.weight,m.weight,z.weight" {
		t.Fatalf("merged weights = %q, want a.weight,b.weight,c.weight,d.weight,m.weight,z.weight", got)
	}
	if _, err := h.client.Sync(ctx, &pb.SyncRequest{SessionId: h.sid}); err != nil {
		t.Fatalf("Sync after multi-chunk load failed (session expired): %v", err)
	}
}

func TestLoadModelWeights_ChunkedFilteredTensorNames(t *testing.T) {
	ctx := t.Context()
	shas := []string{
		strings.Repeat("a", 64), strings.Repeat("b", 64),
		strings.Repeat("c", 64), strings.Repeat("d", 64),
	}
	shardTensors := map[string][]string{
		shas[0]: {"layer0.q", "layer0.k"},
		shas[1]: {"layer1.q"},
		shas[2]: {"layer2.q", "layer2.v"},
		shas[3]: {"head.w"},
	}
	indexedManifest, idxSha, idxBody := buildIndexedShardsManifest(t, shas, shardTensors)
	storeSrv := startFakeModelstoreForWeights(t, map[string]weightstore.Manifest{
		"org/indexed:main": indexedManifest,
		"org/unindexed:main": {
			SchemaVersion: 2,
			Layers: []weightstore.Layer{
				{Digest: "sha256:" + shas[0], Annotations: map[string]string{weightstore.AnnotationTitle: "part1.safetensors"}},
				{Digest: "sha256:" + shas[1], Annotations: map[string]string{weightstore.AnnotationTitle: "part2.safetensors"}},
				{Digest: "sha256:" + shas[2], Annotations: map[string]string{weightstore.AnnotationTitle: "part3.safetensors"}},
			},
		},
	}, map[string][]byte{idxSha: idxBody})

	h := newChunkedWeightsHarness(t, storeSrv.URL, nil)
	h.worker.onLoadWeights = func(req *pb.LoadModelWeightsRequest, alloc func() uint64) (*pb.LoadModelWeightsResponse, error) {
		available := make(map[string]bool)
		for _, b := range req.GetBlobs() {
			for _, name := range shardTensors[b.GetSha256()] {
				available[name] = true
			}
		}
		var names []string
		if len(req.GetTensorNames()) > 0 {
			for _, name := range req.GetTensorNames() {
				if !available[name] {
					return nil, status.Errorf(codes.NotFound, "requested tensor(s) not found in weight blobs: %s", name)
				}
				names = append(names, name)
			}
		} else {
			for name := range available {
				names = append(names, name)
			}
		}
		slices.Sort(names)
		weights := make([]*pb.NamedTensorMeta, 0, len(names))
		for _, name := range names {
			weights = append(weights, fakeReadOnlyWeight(name, alloc()))
		}
		return &pb.LoadModelWeightsResponse{Weights: weights}, nil
	}

	// 1. Indexed filtered load routes each requested tensor to the chunk holding its shard and skips unreferenced shards.
	resp, err := h.client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
		SessionId:   h.sid,
		Artifact:    "org/indexed:main",
		TensorNames: []string{"head.w", "layer2.v", "layer0.q", "layer0.q"},
	})
	if err != nil {
		t.Fatalf("LoadModelWeights(indexed filtered): %v", err)
	}
	h.worker.mu.Lock()
	if len(h.worker.loadWeightsCalls) != 2 ||
		strings.Join(h.worker.loadWeightsCalls[0].GetTensorNames(), ",") != "layer0.q,layer2.v" ||
		strings.Join(h.worker.loadWeightsCalls[1].GetTensorNames(), ",") != "head.w" {
		t.Fatalf("worker chunk tensor_names = %+v, want [layer0.q layer2.v] and [head.w]", h.worker.loadWeightsCalls)
	}
	h.worker.mu.Unlock()
	h.agent.mu.Lock()
	if len(h.agent.stageBlobCalls) != 2 ||
		strings.Join(h.agent.stageBlobCalls[0].GetNames(), ",") != shas[0]+","+shas[2] ||
		strings.Join(h.agent.stageBlobCalls[1].GetNames(), ",") != shas[3] {
		t.Fatalf("StageBlobs calls = %+v, want [%s,%s] and [%s]", h.agent.stageBlobCalls, shas[0], shas[2], shas[3])
	}
	h.agent.mu.Unlock()
	if got := strings.Join(weightNames(resp.GetWeights()), ","); got != "head.w,layer0.q,layer2.v" {
		t.Fatalf("returned weights = %q, want head.w,layer0.q,layer2.v", got)
	}

	// 2. Missing tensor on an indexed artifact fails with NotFound before staging or calling the worker.
	if _, err := h.client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
		SessionId:   h.sid,
		Artifact:    "org/indexed:main",
		TensorNames: []string{"layer0.q", "does.not.exist"},
	}); status.Code(err) != codes.NotFound {
		t.Fatalf("LoadModelWeights(missing indexed tensor) code = %v, want NotFound (err=%v)", status.Code(err), err)
	}
	h.agent.mu.Lock()
	if len(h.agent.stageBlobCalls) != 2 {
		t.Fatalf("StageBlobs calls after missing tensor = %d, want 2", len(h.agent.stageBlobCalls))
	}
	h.agent.mu.Unlock()

	// 3. Unindexed multi-shard filtered load falls back to a single batch so the worker resolves or rejects names.
	unindexedResp, err := h.client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
		SessionId:   h.sid,
		Artifact:    "org/unindexed:main",
		TensorNames: []string{"layer0.k", "layer2.q"},
	})
	if err != nil || len(unindexedResp.GetWeights()) != 2 {
		t.Fatalf("LoadModelWeights(unindexed filtered) = (%+v, %v), want 2 weights", unindexedResp, err)
	}
	h.agent.mu.Lock()
	lastStage := h.agent.stageBlobCalls[len(h.agent.stageBlobCalls)-1].GetNames()
	h.agent.mu.Unlock()
	if strings.Join(lastStage, ",") != shas[0]+","+shas[1]+","+shas[2] {
		t.Fatalf("unindexed filtered StageBlobs = %v, want all 3 shards", lastStage)
	}
	if _, err := h.client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
		SessionId:   h.sid,
		Artifact:    "org/unindexed:main",
		TensorNames: []string{"layer0.k", "missing.w"},
	}); status.Code(err) != codes.NotFound {
		t.Fatalf("LoadModelWeights(missing unindexed tensor) code = %v, want NotFound (err=%v)", status.Code(err), err)
	}
}

func TestLoadModelWeights_ChunkFailureFreesEarlierHandles(t *testing.T) {
	ctx := t.Context()
	shas := []string{
		strings.Repeat("1", 64), strings.Repeat("2", 64), strings.Repeat("3", 64),
		strings.Repeat("4", 64), strings.Repeat("5", 64),
	}
	layers := make([]weightstore.Layer, len(shas))
	for i, sha := range shas {
		layers[i] = weightstore.Layer{
			Digest:      "sha256:" + sha,
			Annotations: map[string]string{weightstore.AnnotationTitle: fmt.Sprintf("shard-%d.safetensors", i+1)},
		}
	}
	storeSrv := startFakeModelstoreForWeights(t, map[string]weightstore.Manifest{
		"org/five-shards:main": {SchemaVersion: 2, Layers: layers},
	}, nil)

	assertFreedAll := func(t *testing.T, h *chunkedWeightsHarness, wantFreed int) {
		t.Helper()
		h.worker.mu.Lock()
		defer h.worker.mu.Unlock()
		if len(h.worker.freeTensorCalls) != 1 || len(h.worker.freeTensorCalls[0].GetHandles()) != wantFreed {
			t.Fatalf("FreeTensors calls = %+v, want 1 call freeing %d handles", h.worker.freeTensorCalls, wantFreed)
		}
		if live := len(h.worker.sessions[h.sid].tensors); live != 0 {
			t.Fatalf("leaked tensors in worker session = %d, want 0", live)
		}
	}

	blobWeights := func(req *pb.LoadModelWeightsRequest, alloc func() uint64) *pb.LoadModelWeightsResponse {
		weights := make([]*pb.NamedTensorMeta, 0, len(req.GetBlobs()))
		for _, b := range req.GetBlobs() {
			weights = append(weights, fakeReadOnlyWeight(b.GetFilename(), alloc()))
		}
		return &pb.LoadModelWeightsResponse{Weights: weights}
	}

	t.Run("worker error on third chunk frees chunks 0 and 1", func(t *testing.T) {
		h := newChunkedWeightsHarness(t, storeSrv.URL, nil)
		var chunkCalls int
		h.worker.onLoadWeights = func(req *pb.LoadModelWeightsRequest, alloc func() uint64) (*pb.LoadModelWeightsResponse, error) {
			chunkCalls++
			if chunkCalls == 3 {
				return nil, status.Error(codes.ResourceExhausted, "simulated CUDA OOM on chunk 2")
			}
			return blobWeights(req, alloc), nil
		}

		_, err := h.client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
			SessionId: h.sid,
			Artifact:  "org/five-shards:main",
		})
		if status.Code(err) != codes.ResourceExhausted {
			t.Fatalf("code = %v, want ResourceExhausted (err=%v)", status.Code(err), err)
		}
		assertFreedAll(t, h, 4)
	})

	t.Run("stage error on second chunk frees chunk 0", func(t *testing.T) {
		h := newChunkedWeightsHarness(t, storeSrv.URL, nil)
		var stageCalls int
		h.agent.onStageBlobs = func(_ context.Context, _ *pb.StageBlobsRequest) error {
			stageCalls++
			if stageCalls == 2 {
				return status.Error(codes.Unavailable, "simulated modelstore disconnect")
			}
			return nil
		}

		_, err := h.client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
			SessionId: h.sid,
			Artifact:  "org/five-shards:main",
		})
		if status.Code(err) != codes.Unavailable {
			t.Fatalf("code = %v, want Unavailable (err=%v)", status.Code(err), err)
		}
		assertFreedAll(t, h, 2)
	})

	t.Run("caller cancellation on second chunk frees chunk 0", func(t *testing.T) {
		h := newChunkedWeightsHarness(t, storeSrv.URL, nil)
		loadCtx, cancel := context.WithCancel(ctx)
		defer cancel()
		var stageCalls int
		h.agent.onStageBlobs = func(stageCtx context.Context, _ *pb.StageBlobsRequest) error {
			stageCalls++
			if stageCalls == 2 {
				cancel()
				<-stageCtx.Done()
				return status.FromContextError(stageCtx.Err()).Err()
			}
			return nil
		}

		// Invoke the server handler directly so the call returns only after
		// server-side best-effort FreeTensors cleanup completes.
		_, err := h.router.LoadModelWeights(loadCtx, &pb.LoadModelWeightsRequest{
			SessionId: h.sid,
			Artifact:  "org/five-shards:main",
		})
		if status.Code(err) != codes.Canceled {
			t.Fatalf("code = %v, want Canceled (err=%v)", status.Code(err), err)
		}
		assertFreedAll(t, h, 2)
	})

	t.Run("duplicate tensor across chunks fails and frees all handles", func(t *testing.T) {
		h := newChunkedWeightsHarness(t, storeSrv.URL, nil)
		var chunkCalls int
		h.worker.onLoadWeights = func(req *pb.LoadModelWeightsRequest, alloc func() uint64) (*pb.LoadModelWeightsResponse, error) {
			chunkCalls++
			if chunkCalls == 2 {
				return &pb.LoadModelWeightsResponse{
					Weights: []*pb.NamedTensorMeta{
						fakeReadOnlyWeight("unique.w", alloc()),
						fakeReadOnlyWeight("shard-1.safetensors", alloc()),
					},
				}, nil
			}
			return blobWeights(req, alloc), nil
		}

		_, err := h.client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
			SessionId: h.sid,
			Artifact:  "org/five-shards:main",
		})
		if status.Code(err) != codes.InvalidArgument || !strings.Contains(err.Error(), "duplicate tensor") {
			t.Fatalf("err = %v, want InvalidArgument mentioning duplicate tensor", err)
		}
		assertFreedAll(t, h, 4)
	})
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
	return startTestGRPC(t, func(s *grpc.Server) {
		pb.RegisterTensorWorkerServer(s, worker)
	})
}

func startRouterGRPC(t *testing.T, routerSrv *Server) pb.TensorWorkerClient {
	t.Helper()
	t.Cleanup(func() { _ = routerSrv.Close() })
	addr := startTestGRPC(t, func(s *grpc.Server) {
		pb.RegisterEngineServer(s, routerSrv)
		pb.RegisterTensorWorkerServer(s, routerSrv)
	})

	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	return pb.NewTensorWorkerClient(conn)
}

func TestTensorWorker_EndToEnd_FakeAgentAndWorker(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	worker.deviceProps = &pb.DeviceProperties{
		Name:                "NVIDIA L4",
		Major:               8,
		Minor:               9,
		TotalMemoryBytes:    24 << 30,
		FreeMemoryBytes:     18 << 30,
		MultiProcessorCount: 58,
		MemoryClockRateKhz:  6251000,
		MemoryBusWidthBits:  192,
		ClockRateKhz:        2040000,
		L2CacheSizeBytes:    48 << 20,
		IsIntegrated:        false,
		WarpSize:            32,
	}
	workerAddr := startFakeWorkerServer(t, worker)

	agentSrv := &fakeAgent{endpoint: workerAddr}
	agentAddr := startAgent(t, agentSrv)

	routerSrv := NewServer(nil, "", "", "")
	routerSrv.UseLocalAgent(agentAddr)
	client := startRouterGRPC(t, routerSrv)

	// 1. CreateSession starts "executor" on the local agent and tracks the session.
	sessResp, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sessResp.GetSessionId()
	if sid == "" || sessResp.GetDevice() != "cuda:0" {
		t.Fatalf("unexpected CreateSession response: %+v", sessResp)
	}
	if !proto.Equal(sessResp.GetDeviceProperties(), worker.deviceProps) {
		t.Fatalf("CreateSession device_properties = %+v, want %+v", sessResp.GetDeviceProperties(), worker.deviceProps)
	}
	if len(agentSrv.startCalls) != 1 || agentSrv.startCalls[0].GetId() != "executor" || agentSrv.startCalls[0].GetProcess() != "executor" {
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

	if _, err := client.Sync(ctx, &pb.SyncRequest{SessionId: sid}); err != nil {
		t.Fatalf("Sync: %v", err)
	}
	if _, err := client.Sync(ctx, &pb.SyncRequest{SessionId: sid, Wait: proto.Bool(false)}); err != nil {
		t.Fatalf("Sync(wait=false): %v", err)
	}
	worker.mu.Lock()
	gotSyncWaits := append([]*bool(nil), worker.syncWaits...)
	worker.mu.Unlock()
	if len(gotSyncWaits) != 2 || gotSyncWaits[0] != nil || gotSyncWaits[1] == nil || *gotSyncWaits[1] {
		t.Fatalf("forwarded Sync wait flags = %v, want [nil, false]", gotSyncWaits)
	}

	// Verify CallFunctionLoop forwards request fields, returns response, and touches session activity.
	sessBeforeLoop, ok := routerSrv.workerSessions.Get(sid)
	if !ok {
		t.Fatalf("expected tracked session %q", sid)
	}
	staleUnixNano := time.Now().Add(-time.Minute).UnixNano()
	sessBeforeLoop.lastUsedUnixNano.Store(staleUnixNano)
	stopIdx := uint32(1)
	loopResp, err := client.CallFunctionLoop(ctx, &pb.CallFunctionLoopRequest{
		SessionId:            sid,
		FunctionHandle:       7,
		InputHandles:         []uint64{sumHandle},
		MaxIterations:        4,
		LoopCarried:          []*pb.LoopCarriedBinding{{OutputIndex: 0, InputIndex: 0}},
		CollectOutputIndices: []uint32{0},
		StopOutputIndex:      &stopIdx,
		StopCheckInterval:    2,
		FreeHandles:          []uint64{99},
	})
	if err != nil {
		t.Fatalf("CallFunctionLoop: %v", err)
	}
	if loopResp.GetIterationsRun() != 4 || len(loopResp.GetOutputs()) != 1 || len(loopResp.GetCollectedOutputs()) != 1 {
		t.Fatalf("CallFunctionLoop = %+v, want iterations_run=4, 1 output, 1 collected", loopResp)
	}
	worker.mu.Lock()
	var gotLoopReq *pb.CallFunctionLoopRequest
	if len(worker.callLoopCalls) == 1 {
		gotLoopReq = worker.callLoopCalls[0]
	}
	worker.mu.Unlock()
	if gotLoopReq == nil || gotLoopReq.GetFunctionHandle() != 7 || gotLoopReq.GetMaxIterations() != 4 || gotLoopReq.GetStopOutputIndex() != 1 || gotLoopReq.GetStopCheckInterval() != 2 {
		t.Fatalf("forwarded CallFunctionLoop request = %+v, want handle=7 max_iterations=4 stop=1 interval=2", gotLoopReq)
	}
	if gotLastUsed := sessBeforeLoop.lastUsedUnixNano.Load(); gotLastUsed <= staleUnixNano {
		t.Fatalf("expected CallFunctionLoop to touch session lastUsedUnixNano (%d <= %d)", gotLastUsed, staleUnixNano)
	}
	if _, err := client.FreeTensors(ctx, &pb.FreeTensorsRequest{
		SessionId: sid,
		Handles: []uint64{
			loopResp.GetOutputs()[0].GetHandle(),
			loopResp.GetCollectedOutputs()[0].GetHandle(),
		},
	}); err != nil {
		t.Fatalf("FreeTensors(CallFunctionLoop outputs): %v", err)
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
		{"Sync", func() error {
			_, err := client.Sync(ctx, &pb.SyncRequest{SessionId: sid})
			return err
		}},
		{"DefineFunction", func() error {
			_, err := client.DefineFunction(ctx, &pb.DefineFunctionRequest{SessionId: sid})
			return err
		}},
		{"LoadCompiledFunction", func() error {
			_, err := client.LoadCompiledFunction(ctx, &pb.LoadCompiledFunctionRequest{
				SessionId:  sid,
				Model:      "org/tiny",
				PackageKey: "linear_add_pkg",
			})
			return err
		}},
		{"CallFunction", func() error {
			_, err := client.CallFunction(ctx, &pb.CallFunctionRequest{SessionId: sid, Handle: 1})
			return err
		}},
		{"CallFunctionLoop", func() error {
			_, err := client.CallFunctionLoop(ctx, &pb.CallFunctionLoopRequest{SessionId: sid, FunctionHandle: 1, MaxIterations: 1})
			return err
		}},
		{"FreeFunctions", func() error {
			_, err := client.FreeFunctions(ctx, &pb.FreeFunctionsRequest{SessionId: sid, Handles: []uint64{99}})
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
		if _, err := client.Sync(ctx, &pb.SyncRequest{SessionId: badSID}); status.Code(err) != codes.NotFound {
			t.Errorf("Sync(%q) code = %v, want NotFound", badSID, status.Code(err))
		}
		if _, err := client.DefineFunction(ctx, &pb.DefineFunctionRequest{SessionId: badSID}); status.Code(err) != codes.NotFound {
			t.Errorf("DefineFunction(%q) code = %v, want NotFound", badSID, status.Code(err))
		}
		if _, err := client.CallFunction(ctx, &pb.CallFunctionRequest{SessionId: badSID}); status.Code(err) != codes.NotFound {
			t.Errorf("CallFunction(%q) code = %v, want NotFound", badSID, status.Code(err))
		}
		if _, err := client.CallFunctionLoop(ctx, &pb.CallFunctionLoopRequest{SessionId: badSID}); status.Code(err) != codes.NotFound {
			t.Errorf("CallFunctionLoop(%q) code = %v, want NotFound", badSID, status.Code(err))
		}
		if _, err := client.FreeFunctions(ctx, &pb.FreeFunctionsRequest{SessionId: badSID}); status.Code(err) != codes.NotFound {
			t.Errorf("FreeFunctions(%q) code = %v, want NotFound", badSID, status.Code(err))
		}
		if _, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: badSID}); status.Code(err) != codes.NotFound {
			t.Errorf("GetSessionStats(%q) code = %v, want NotFound", badSID, status.Code(err))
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
	if _, err := client.Sync(ctx, &pb.SyncRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("Sync(empty) code = %v, want InvalidArgument", status.Code(err))
	}
	if _, err := client.DefineFunction(ctx, &pb.DefineFunctionRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("DefineFunction(empty) code = %v, want InvalidArgument", status.Code(err))
	}
	if _, err := client.CallFunction(ctx, &pb.CallFunctionRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("CallFunction(empty) code = %v, want InvalidArgument", status.Code(err))
	}
	if _, err := client.CallFunctionLoop(ctx, &pb.CallFunctionLoopRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("CallFunctionLoop(empty) code = %v, want InvalidArgument", status.Code(err))
	}
	if _, err := client.FreeFunctions(ctx, &pb.FreeFunctionsRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("FreeFunctions(empty) code = %v, want InvalidArgument", status.Code(err))
	}
	if _, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("GetSessionStats(empty) code = %v, want InvalidArgument", status.Code(err))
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

	// 5. RemoveExecutor clears matching workerEndpoints and prunes active sessions.
	routerSrv.RemoveExecutor(ctx, workerAddr)
	if _, ok := routerSrv.workerSessions.Get(sess2.GetSessionId()); ok {
		t.Fatalf("session %q still tracked after RemoveExecutor", sess2.GetSessionId())
	}
	routerSrv.mu.RLock()
	_, epTracked := routerSrv.workerEndpoints[agentAddr]
	routerSrv.mu.RUnlock()
	if epTracked {
		t.Fatalf("workerEndpoints still tracks %q after RemoveExecutor", agentAddr)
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

	agentSrv := &fakeAgent{endpoint: workerAddr}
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

	agentSrv := &fakeAgent{endpoint: addr1}
	agentAddr := startAgent(t, agentSrv)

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

	agentSrv := &fakeAgent{
		endpoint: deadAddr,
		postStartStatus: &pb.ProcessStatus{
			Id:       "executor",
			Process:  "executor",
			State:    "exited with code 1",
			ExitCode: 1,
			Output:   "RuntimeError: CUDA initialization failed",
		},
	}
	agentAddr := startAgent(t, agentSrv)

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
	agentSrv.mu.Lock()
	gotCalls := agentSrv.getProcessCalls
	agentSrv.mu.Unlock()
	if gotCalls != 1 {
		t.Fatalf("GetProcess calls = %d, want 1", gotCalls)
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
	agentSrv.mu.Lock()
	agentSrv.endpoint = liveAddr
	agentSrv.postStartStatus = nil
	agentSrv.mu.Unlock()

	_, err = client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "tpu"})
	if status.Code(err) != codes.InvalidArgument || !strings.Contains(err.Error(), "unsupported device") {
		t.Fatalf("CreateSession running-worker error = %v, want InvalidArgument(unsupported device)", err)
	}
}

func TestTensorWorker_PruneExpiredSessionOnNotFound(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)

	agentSrv := &fakeAgent{endpoint: workerAddr}
	agentAddr := startAgent(t, agentSrv)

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
	if _, err := client.CallFunction(ctx, &pb.CallFunctionRequest{
		SessionId: liveSess.GetSessionId(),
		Handle:    999,
	}); status.Code(err) != codes.NotFound {
		t.Fatalf("CallFunction(missing handle) code = %v, want NotFound", status.Code(err))
	}
	if _, ok := routerSrv.workerSessions.Get(liveSess.GetSessionId()); !ok {
		t.Fatalf("CallFunction NotFound for missing handle must not prune live session %q", liveSess.GetSessionId())
	}

	// 2. Expired session on PutTensor, FreeTensors, DefineFunction, or FreeFunctions
	// NotFound is pruned from workerSessions.
	for _, tc := range []struct {
		name string
		call func(sid string) error
	}{
		{"PutTensor", func(sid string) error {
			_, err := client.PutTensor(ctx, &pb.PutTensorRequest{
				SessionId: sid, Shape: []int64{1}, Dtype: "float32", Data: encodeFloat32Slice([]float32{1}),
			})
			return err
		}},
		{"FreeTensors", func(sid string) error {
			_, err := client.FreeTensors(ctx, &pb.FreeTensorsRequest{SessionId: sid, Handles: []uint64{1}})
			return err
		}},
		{"DefineFunction", func(sid string) error {
			_, err := client.DefineFunction(ctx, &pb.DefineFunctionRequest{SessionId: sid})
			return err
		}},
		{"FreeFunctions", func(sid string) error {
			_, err := client.FreeFunctions(ctx, &pb.FreeFunctionsRequest{SessionId: sid, Handles: []uint64{1}})
			return err
		}},
	} {
		sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
		if err != nil {
			t.Fatalf("CreateSession(%s): %v", tc.name, err)
		}
		worker.mu.Lock()
		delete(worker.sessions, sess.GetSessionId())
		worker.mu.Unlock()

		if err := tc.call(sess.GetSessionId()); status.Code(err) != codes.NotFound {
			t.Fatalf("%s(expired) code = %v, want NotFound", tc.name, status.Code(err))
		}
		if _, ok := routerSrv.workerSessions.Get(sess.GetSessionId()); ok {
			t.Errorf("%s NotFound did not prune expired session %q", tc.name, sess.GetSessionId())
		}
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

	checkCmd := exec.Command(pyBin, "-c", "import vxpu.server")
	if root != "" {
		checkCmd.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
	}
	if out, err := checkCmd.CombinedOutput(); err != nil {
		t.Skipf("python vxpu.server unavailable: %v (%s)", err, strings.TrimSpace(string(out)))
	}

	// Compile a small AOTInductor .pt2 package once for the test target device
	// so both plaintext and mTLS runs exercise StagePackages -> LoadCompiledFunction.
	reqDevice := os.Getenv("VXPU_TEST_DEVICE")
	pkgPath := filepath.Join(t.TempDir(), "linear_add_pkg.pt2")
	var pkgBytes []byte
	var pkgSha string
	if !strings.HasPrefix(reqDevice, "xla") && !strings.HasPrefix(reqDevice, "tpu") {
		compileScript := `
import sys, torch
from vxpu import aoti
class LinearAdd(torch.nn.Module):
    def forward(self, a: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.mm(a, w) + b
dev = sys.argv[2] or ("cuda" if torch.cuda.is_available() else "cpu")
a = torch.zeros((2, 3), dtype=torch.float32, device=dev)
w = torch.zeros((3, 2), dtype=torch.float32, device=dev)
b = torch.zeros((2, 2), dtype=torch.float32, device=dev)
ep = torch.export.export(LinearAdd(), (a, w, b))
aoti.compile_package(ep, sys.argv[1])
`
		compileCmd := exec.Command(pyBin, "-c", compileScript, pkgPath, reqDevice)
		if root != "" {
			compileCmd.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
		}
		if out, err := compileCmd.CombinedOutput(); err != nil {
			t.Fatalf("compiling test .pt2 package: %v\n%s", err, string(out))
		}
		var err error
		pkgBytes, err = os.ReadFile(pkgPath)
		if err != nil {
			t.Fatalf("reading compiled test package: %v", err)
		}
		sum := sha256.Sum256(pkgBytes)
		pkgSha = hex.EncodeToString(sum[:])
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
		cfg := procs["executor"]
		cfg.Binary = pyBin
		if root != "" {
			cfg.Env = append(cfg.Env, "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
			venvBin := filepath.Join(root, ".venv/bin")
			if _, err := os.Stat(venvBin); err == nil {
				cfg.Env = append(cfg.Env, "PATH="+venvBin+":"+os.Getenv("PATH"))
			}
		}
		procs["executor"] = cfg

		weightBytes, weightSha := buildTestSafetensors(t, map[string]struct {
			shape []int64
			vals  []float32
		}{
			"model.w": {shape: []int64{3, 2}, vals: []float32{1, -2, 0.5, 1.5, -1, 0.25}},
			"model.b": {shape: []int64{2, 2}, vals: []float32{0.5, -0.5, 1, 2}},
		})
		tokBytes := []byte(`{"version":"1.0","model":{"type":"BPE"}}`)
		tokSum := sha256.Sum256(tokBytes)
		tokSha := hex.EncodeToString(tokSum[:])
		manifests := map[string]weightstore.Manifest{
			"org/tiny:main": {
				SchemaVersion: 2,
				Layers: []weightstore.Layer{
					{
						Digest: "sha256:" + weightSha,
						Size:   int64(len(weightBytes)),
						Annotations: map[string]string{
							"org.opencontainers.image.title": "model.safetensors",
						},
					},
					{
						Digest: "sha256:" + tokSha,
						Size:   int64(len(tokBytes)),
						Annotations: map[string]string{
							"org.opencontainers.image.title": "tokenizer.json",
						},
					},
				},
			},
		}
		blobs := map[string][]byte{weightSha: weightBytes, tokSha: tokBytes}
		if pkgSha != "" {
			manifests[weightstore.PackageRepository("org/tiny")+":linear_add_pkg"] = weightstore.Manifest{
				SchemaVersion: 2,
				Layers: []weightstore.Layer{
					{
						Digest: "sha256:" + pkgSha,
						Size:   int64(len(pkgBytes)),
						Annotations: map[string]string{
							"org.opencontainers.image.title": "linear_add_pkg.pt2",
						},
					},
				},
			}
			blobs[pkgSha] = pkgBytes
		}
		storeSrv := startFakeModelstoreForWeights(t, manifests, blobs)
		ws := weightstore.New(storeSrv.URL)

		agentSrv, err := agent.NewServer("", t.TempDir(), ws)
		if err != nil {
			t.Fatalf("agent.NewServer: %v", err)
		}
		agentSrv.Host = "127.0.0.1"
		agentSrv.TLSDir = agentTLSDir
		agentSrv.Processes = procs

		agentAddr := startAgent(t, agentSrv, agentOpts...)
		t.Cleanup(func() {
			stopCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
			defer cancel()
			_, _ = agentSrv.StopProcess(stopCtx, &pb.StopProcessRequest{Id: "executor"})
		})

		routerSrv.UseLocalAgent(agentAddr)
		routerSrv.UseWeightStore(ws)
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

		// Calling startRuntime on the same agent reuses the single running "executor"
		// process and pooled connection without spawning a second Python process.
		beforeList, err := agentSrv.ListProcesses(ctx, &pb.ListProcessesRequest{})
		if err != nil || len(beforeList.GetProcesses()) != 1 {
			t.Fatalf("ListProcesses after CreateSession = (%+v, %v), want 1 process", beforeList, err)
		}
		execEp, err := routerSrv.startRuntime(ctx, agentAddr)
		if err != nil {
			t.Fatalf("startRuntime on active TensorWorker agent: %v", err)
		}
		if execEp != beforeList.GetProcesses()[0].GetEndpoint() {
			t.Fatalf("startRuntime endpoint = %q, want %q", execEp, beforeList.GetProcesses()[0].GetEndpoint())
		}
		afterList, err := agentSrv.ListProcesses(ctx, &pb.ListProcessesRequest{})
		if err != nil || len(afterList.GetProcesses()) != 1 || afterList.GetProcesses()[0].GetPid() != beforeList.GetProcesses()[0].GetPid() {
			t.Fatalf("ListProcesses after startRuntime = (%+v, %v), want single pid %d", afterList, err, beforeList.GetProcesses()[0].GetPid())
		}
		execConn, err := routerSrv.executorConn(execEp)
		if err != nil {
			t.Fatalf("executorConn(%s): %v", execEp, err)
		}
		workerConn, err := routerSrv.workerConn(execEp)
		if err != nil {
			t.Fatalf("workerConn(%s): %v", execEp, err)
		}
		if execConn != workerConn {
			t.Fatal("executorConn and workerConn returned different connections for the unified endpoint")
		}
		loadRespBefore, err := pb.NewExecutorClient(execConn).GetLoad(ctx, &pb.GetLoadRequest{})
		if err != nil || loadRespBefore.GetState() != pb.LoadState_LOAD_STATE_NONE {
			t.Fatalf("Executor.GetLoad on unified server = (%+v, %v), want LOAD_STATE_NONE", loadRespBefore, err)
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

		// Define and invoke the same 2-op linear layer (A @ W + B) in one CallFunction RPC.
		defFn, err := client.DefineFunction(ctx, &pb.DefineFunctionRequest{
			SessionId: sid,
			Name:      "linear_add",
			NumInputs: 3,
			Ops: []*pb.FunctionOp{
				{
					Op: "aten.mm.default",
					Args: []*pb.OpArg{
						{Kind: &pb.OpArg_ValueSlot{ValueSlot: 0}},
						{Kind: &pb.OpArg_ValueSlot{ValueSlot: 1}},
					},
				},
				{
					Op: "aten.add.Tensor",
					Args: []*pb.OpArg{
						{Kind: &pb.OpArg_ValueSlot{ValueSlot: 3}},
						{Kind: &pb.OpArg_ValueSlot{ValueSlot: 2}},
					},
				},
			},
			OutputSlots: []uint32{4},
			SlotMeta: []*pb.SlotMeta{
				{Shape: []int64{2, 3}, Dtype: "float32"},
				{Shape: []int64{3, 2}, Dtype: "float32"},
				{Shape: []int64{2, 2}, Dtype: "float32"},
				{Shape: []int64{2, 2}, Dtype: "float32"},
				{Shape: []int64{2, 2}, Dtype: "float32"},
			},
		})
		if err != nil {
			t.Fatalf("DefineFunction: %v", err)
		}
		if _, err := client.DefineFunction(ctx, &pb.DefineFunctionRequest{
			SessionId: sid,
			NumInputs: 1,
			SlotMeta:  []*pb.SlotMeta{{Shape: []int64{-1}, Dtype: "float32"}},
		}); status.Code(err) != codes.InvalidArgument {
			t.Fatalf("DefineFunction(invalid slot_meta) err = %v, want InvalidArgument", err)
		}
		fnCall, err := client.CallFunction(ctx, &pb.CallFunctionRequest{
			SessionId: sid,
			Handle:    defFn.GetHandle(),
			InputHandles: []uint64{
				putA.GetTensor().GetHandle(),
				putW.GetTensor().GetHandle(),
				putB.GetTensor().GetHandle(),
			},
		})
		if err != nil || len(fnCall.GetOutputs()) != 1 {
			t.Fatalf("CallFunction = (%+v, %v), want 1 output", fnCall, err)
		}
		gotFn, err := client.GetTensor(ctx, &pb.GetTensorRequest{
			SessionId: sid,
			Handle:    fnCall.GetOutputs()[0].GetHandle(),
		})
		if err != nil {
			t.Fatalf("GetTensor(CallFunction): %v", err)
		}
		fnVals := decodeFloat32Slice(gotFn.GetData())
		for i, w := range want {
			if fnVals[i] != vals[i] || math.Abs(float64(fnVals[i]-w)) > 1e-5 {
				t.Fatalf("fnVals[%d] = %v, RunOp = %v, want %v", i, fnVals[i], vals[i], w)
			}
		}
		freeFnResp, err := client.FreeFunctions(ctx, &pb.FreeFunctionsRequest{
			SessionId: sid,
			Handles:   []uint64{defFn.GetHandle(), 999},
		})
		if err != nil || freeFnResp.GetFreedCount() != 1 {
			t.Fatalf("FreeFunctions = (%+v, %v), want (freed=1, nil)", freeFnResp, err)
		}

		// Load model.w and model.b directly from modelstore via agent StageBlobs + --blob-dir.
		loadResp, err := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
			SessionId: sid,
			Artifact:  "org/tiny:main",
		})
		if err != nil {
			t.Fatalf("LoadModelWeights: %v", err)
		}
		loadedByName := make(map[string]*pb.TensorMeta, len(loadResp.GetWeights()))
		for _, item := range loadResp.GetWeights() {
			loadedByName[item.GetName()] = item.GetTensor()
			if !item.GetTensor().GetReadOnly() {
				t.Fatalf("loaded weight %q read_only = false, want true", item.GetName())
			}
		}
		wMeta, okW := loadedByName["model.w"]
		bMeta, okB := loadedByName["model.b"]
		if !okW || !okB {
			t.Fatalf("loaded weights = %v, want model.w and model.b", loadedByName)
		}

		// Mutating a loaded weight handle in place is rejected.
		if _, err := client.RunOp(ctx, &pb.RunOpRequest{
			SessionId: sid,
			Op:        "aten.zero_.default",
			Args:      []*pb.OpArg{{Kind: &pb.OpArg_TensorHandle{TensorHandle: wMeta.GetHandle()}}},
		}); status.Code(err) != codes.FailedPrecondition {
			t.Fatalf("zero_ on loaded weight code = %v, want FailedPrecondition", status.Code(err))
		}

		// RunOp using the staged weight handle produces the same result as PutTensor.
		stagedMM, err := client.RunOp(ctx, &pb.RunOpRequest{
			SessionId: sid,
			Op:        "aten.mm.default",
			Args: []*pb.OpArg{
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: putA.GetTensor().GetHandle()}},
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: wMeta.GetHandle()}},
			},
		})
		if err != nil {
			t.Fatalf("RunOp(mm with staged weight): %v", err)
		}
		stagedAdd, err := client.RunOp(ctx, &pb.RunOpRequest{
			SessionId: sid,
			Op:        "aten.add.Tensor",
			Args: []*pb.OpArg{
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: stagedMM.GetResult().GetTensor().GetHandle()}},
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: bMeta.GetHandle()}},
			},
		})
		if err != nil {
			t.Fatalf("RunOp(add with staged bias): %v", err)
		}
		gotStaged, err := client.GetTensor(ctx, &pb.GetTensorRequest{
			SessionId: sid,
			Handle:    stagedAdd.GetResult().GetTensor().GetHandle(),
		})
		if err != nil {
			t.Fatalf("GetTensor(staged): %v", err)
		}
		stagedVals := decodeFloat32Slice(gotStaged.GetData())
		for i, w := range want {
			if math.Abs(float64(stagedVals[i]-w)) > 1e-5 {
				t.Fatalf("stagedVals[%d] = %v, want %v", i, stagedVals[i], w)
			}
		}

		// Verify live RouterStatus reports the active worker, session, shared
		// weights, and per-tier occupancy over plaintext and mTLS.
		liveStatus := routerSrv.RouterStatus()
		if len(liveStatus.GetWorkers()) != 1 {
			t.Fatalf("len(RouterStatus.Workers) = %d, want 1", len(liveStatus.GetWorkers()))
		}
		workerInfo := liveStatus.GetWorkers()[0]
		if workerInfo.GetLastError() != "" {
			t.Fatalf("RouterStatus.Workers[0].LastError = %q, want empty", workerInfo.GetLastError())
		}
		if workerInfo.GetDevice() != sess.GetDevice() || workerInfo.GetActiveSessions() != 1 || workerInfo.GetSharedDeviceWeights() != 2 {
			t.Fatalf("RouterStatus.Workers[0] = (device=%q, sessions=%d, shared=%d), want (%q, 1, 2)",
				workerInfo.GetDevice(), workerInfo.GetActiveSessions(), workerInfo.GetSharedDeviceWeights(), sess.GetDevice())
		}
		if len(workerInfo.GetTiers()) != 5 || workerInfo.GetTiers()[0].GetHandleCount() != 9 || workerInfo.GetTiers()[0].GetUsedBytes() <= 0 {
			t.Fatalf("RouterStatus.Workers[0].Tiers = %+v, want 5 tiers with 9 device handles", workerInfo.GetTiers())
		}

		wantFreedTensors := uint64(9)
		wantFreedFunctions := uint64(0)
		if pkgSha != "" {
			// Load the compiled .pt2 package via agent StagePackages + VXPU_AOTI_CACHE_DIR
			// and invoke it directly on the staged read-only weight handles.
			compFn, err := client.LoadCompiledFunction(ctx, &pb.LoadCompiledFunctionRequest{
				SessionId:  sid,
				Name:       "compiled_linear_add",
				Model:      "org/tiny",
				PackageKey: "linear_add_pkg",
			})
			if err != nil {
				t.Fatalf("LoadCompiledFunction: %v", err)
			}
			if compFn.GetName() != "compiled_linear_add" || compFn.GetNumInputs() != 3 || compFn.GetNumOutputs() != 1 {
				t.Fatalf("LoadCompiledFunction = %+v, want name=compiled_linear_add inputs=3 outputs=1", compFn)
			}
			compCall, err := client.CallFunction(ctx, &pb.CallFunctionRequest{
				SessionId: sid,
				Handle:    compFn.GetHandle(),
				InputHandles: []uint64{
					putA.GetTensor().GetHandle(),
					wMeta.GetHandle(),
					bMeta.GetHandle(),
				},
			})
			if err != nil || len(compCall.GetOutputs()) != 1 {
				t.Fatalf("CallFunction(compiled) = (%+v, %v), want 1 output", compCall, err)
			}
			gotComp, err := client.GetTensor(ctx, &pb.GetTensorRequest{
				SessionId: sid,
				Handle:    compCall.GetOutputs()[0].GetHandle(),
			})
			if err != nil {
				t.Fatalf("GetTensor(compiled): %v", err)
			}
			compVals := decodeFloat32Slice(gotComp.GetData())
			for i, w := range want {
				if math.Abs(float64(compVals[i]-w)) > 1e-5 {
					t.Fatalf("compVals[%d] = %v, want %v", i, compVals[i], w)
				}
			}
			// Compose the compiled output handle back into an eager RunOp call.
			compPlusB, err := client.RunOp(ctx, &pb.RunOpRequest{
				SessionId: sid,
				Op:        "aten.add.Tensor",
				Args: []*pb.OpArg{
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: compCall.GetOutputs()[0].GetHandle()}},
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: bMeta.GetHandle()}},
				},
			})
			if err != nil {
				t.Fatalf("RunOp(add after compiled): %v", err)
			}
			gotPost, err := client.GetTensor(ctx, &pb.GetTensorRequest{
				SessionId: sid,
				Handle:    compPlusB.GetResult().GetTensor().GetHandle(),
			})
			if err != nil {
				t.Fatalf("GetTensor(post compiled RunOp): %v", err)
			}
			postVals := decodeFloat32Slice(gotPost.GetData())
			wantPost := []float32{0.0, 0.75, 2.5, 5.0}
			for i, w := range wantPost {
				if math.Abs(float64(postVals[i]-w)) > 1e-5 {
					t.Fatalf("postVals[%d] = %v, want %v", i, postVals[i], w)
				}
			}
			wantFreedTensors += 2
			wantFreedFunctions = 1
		}

		// Verify GetSessionStats proxying and RouterStatus.Sessions against the
		// real Python TensorWorker over plaintext and mTLS.
		sessStats, err := client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: sid})
		if err != nil {
			t.Fatalf("GetSessionStats: %v", err)
		}
		if sessStats.GetSessionId() != sid || sessStats.GetLiveTensors() != wantFreedTensors || sessStats.GetLiveFunctions() != wantFreedFunctions {
			t.Fatalf("GetSessionStats = %+v, want session=%q tensors=%d functions=%d", sessStats, sid, wantFreedTensors, wantFreedFunctions)
		}
		if pkgSha != "" && (len(sessStats.GetFunctions()) == 0 || sessStats.GetFunctions()[len(sessStats.GetFunctions())-1].GetCallCount() < 1) {
			t.Fatalf("GetSessionStats.Functions = %+v, want recorded compiled_linear_add call", sessStats.GetFunctions())
		}
		withStatsStatus := routerSrv.RouterStatus()
		if len(withStatsStatus.GetSessions()) != 1 || withStatsStatus.GetSessions()[0].GetSessionId() != sid || withStatsStatus.GetSessions()[0].GetStatsUnavailable() {
			t.Fatalf("RouterStatus.Sessions = %+v, want 1 live interactive session %q", withStatsStatus.GetSessions(), sid)
		}

		// Save computed/fine-tuned handles directly from the worker to modelstore,
		// inheriting tokenizer.json from org/tiny:main and bundling config.json.
		saveResp, err := client.SaveModelWeights(ctx, &pb.SaveModelWeightsRequest{
			SessionId: sid,
			Artifact:  "Org/Tiny-FT:main",
			Tensors: []*pb.NamedTensorHandle{
				{Name: "model.out", Handle: stagedAdd.GetResult().GetTensor().GetHandle()},
				{Name: "model.w", Handle: wMeta.GetHandle()},
			},
			Files: []*pb.ArtifactFile{
				{Path: "config.json", Data: []byte(`{"model_type":"tiny","hidden_size":2}`)},
			},
			BaseArtifact: "org/tiny:main",
		})
		if err != nil {
			t.Fatalf("SaveModelWeights: %v", err)
		}
		if saveResp.GetArtifact() != "org/tiny-ft:main" || saveResp.GetTensorCount() != 2 || len(saveResp.GetCommit()) != 64 || !strings.HasPrefix(saveResp.GetWeightsDigest(), "sha256:") || saveResp.GetWeightsBytes() == 0 {
			t.Fatalf("SaveModelWeights = %+v, want artifact=org/tiny-ft:main tensor_count=2 64-char non-Hub commit and weights blob metadata", saveResp)
		}

		// Verify modelstore serves the published artifact with Hub commit metadata
		// so vxpu can compile and serve it immediately.
		resolvedCommit, err := ws.ResolveCommit(ctx, "Org/Tiny-FT", "main")
		if err != nil || resolvedCommit != saveResp.GetCommit() {
			t.Fatalf("ResolveCommit = (%q, %v), want (%q, nil)", resolvedCommit, err, saveResp.GetCommit())
		}
		pubManifest, err := ws.GetManifest(ctx, "org/tiny-ft", saveResp.GetCommit())
		if err != nil {
			t.Fatalf("GetManifest(commit): %v", err)
		}
		if pubManifest.ArtifactType != weightstore.ArtifactWeights ||
			pubManifest.Annotations[weightstore.AnnotationHubRepo] != "Org/Tiny-FT" ||
			pubManifest.Annotations[weightstore.AnnotationHubRevision] != "main" {
			t.Fatalf("published manifest metadata = %+v", pubManifest)
		}
		var titles []string
		for _, l := range pubManifest.Layers {
			titles = append(titles, l.Annotations["org.opencontainers.image.title"])
		}
		if strings.Join(titles, ",") != "config.json,model.safetensors,tokenizer.json" {
			t.Fatalf("published layer titles = %v, want [config.json model.safetensors tokenizer.json]", titles)
		}

		// Reload the published artifact in a fresh session and verify bit-identical bytes.
		sess2, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: reqDevice})
		if err != nil {
			t.Fatalf("CreateSession(reload): %v", err)
		}
		reloaded, err := client.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{
			SessionId: sess2.GetSessionId(),
			Artifact:  "Org/Tiny-FT:main",
		})
		if err != nil {
			t.Fatalf("LoadModelWeights(published): %v", err)
		}
		reloadedByName := make(map[string]uint64, len(reloaded.GetWeights()))
		for _, item := range reloaded.GetWeights() {
			reloadedByName[item.GetName()] = item.GetTensor().GetHandle()
		}
		gotReloadedOut, err := client.GetTensor(ctx, &pb.GetTensorRequest{
			SessionId: sess2.GetSessionId(),
			Handle:    reloadedByName["model.out"],
		})
		if err != nil {
			t.Fatalf("GetTensor(reloaded model.out): %v", err)
		}
		if !bytes.Equal(gotReloadedOut.GetData(), gotStaged.GetData()) {
			t.Fatalf("reloaded model.out bytes differ from saved tensor")
		}
		if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sess2.GetSessionId()}); err != nil {
			t.Fatalf("CloseSession(reload): %v", err)
		}

		closeResp, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid})
		if err != nil || closeResp.GetFreedTensors() != wantFreedTensors || closeResp.GetFreedFunctions() != wantFreedFunctions {
			t.Fatalf("CloseSession = (%+v, %v), want (freed_tensors=%d, freed_functions=%d, nil)", closeResp, err, wantFreedTensors, wantFreedFunctions)
		}

		afterCloseStatus := routerSrv.RouterStatus()
		if len(afterCloseStatus.GetWorkers()) != 1 || afterCloseStatus.GetWorkers()[0].GetActiveSessions() != 0 || afterCloseStatus.GetWorkers()[0].GetTiers()[0].GetHandleCount() != 0 {
			t.Fatalf("RouterStatus after CloseSession = %+v, want 0 active sessions and 0 device handles", afterCloseStatus.GetWorkers())
		}
		if len(afterCloseStatus.GetSessions()) != 0 {
			t.Fatalf("RouterStatus.Sessions after CloseSession = %+v, want empty", afterCloseStatus.GetSessions())
		}

		if _, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: addResp.GetResult().GetTensor().GetHandle()}); status.Code(err) != codes.NotFound {
			t.Fatalf("GetTensor after CloseSession code = %v, want NotFound", status.Code(err))
		}
	}

	t.Run("plaintext", func(t *testing.T) { runCase(t, false) })
	t.Run("mtls", func(t *testing.T) { runCase(t, true) })
}

func startRouterWithRealWorker(t *testing.T, checkImport string) (string, string, string) {
	t.Helper()
	return startRouterWithRealWorkerAndStore(t, checkImport, "")
}

func startRouterWithRealWorkerAndStore(t *testing.T, checkImport string, modelstoreURL string) (string, string, string) {
	t.Helper()
	root := findRouterTestGitRoot()
	if root == "" {
		t.Skip("repo root with vxpu/python not found")
	}
	pyBin := findRouterTestPythonBin(root)
	pyPath := filepath.Join(root, "vxpu/python")

	checkCmd := exec.Command(pyBin, "-c", checkImport)
	checkCmd.Env = append(os.Environ(), "PYTHONPATH="+pyPath)
	if out, err := checkCmd.CombinedOutput(); err != nil {
		t.Skipf("python dependencies unavailable (%s): %v (%s)", checkImport, err, strings.TrimSpace(string(out)))
	}

	ctx := t.Context()

	procs := agent.DefaultProcesses()
	cfg := procs["executor"]
	cfg.Binary = pyBin
	cfg.Env = append(cfg.Env, "PYTHONPATH="+pyPath)
	if venvBin := filepath.Join(root, ".venv/bin"); func() bool { _, err := os.Stat(venvBin); return err == nil }() {
		cfg.Env = append(cfg.Env, "PATH="+venvBin+":"+os.Getenv("PATH"))
	}
	procs["executor"] = cfg

	var ws *weightstore.Client
	if modelstoreURL != "" {
		ws = weightstore.New(modelstoreURL)
	}

	agentSrv, err := agent.NewServer("", t.TempDir(), ws)
	if err != nil {
		t.Fatalf("agent.NewServer: %v", err)
	}
	agentSrv.Host = "127.0.0.1"
	agentSrv.Processes = procs

	agentAddr := startAgent(t, agentSrv)
	t.Cleanup(func() {
		stopCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		_, _ = agentSrv.StopProcess(stopCtx, &pb.StopProcessRequest{Id: "executor"})
	})

	routerSrv := NewServer(nil, "", "", "")
	if ws != nil {
		routerSrv.UseWeightStore(ws)
	}
	routerSrv.UseLocalAgent(agentAddr)
	routerAddr := startTestGRPC(t, func(s *grpc.Server) {
		pb.RegisterTensorWorkerServer(s, routerSrv)
	}, grpc.MaxRecvMsgSize(workerMaxMsgSize), grpc.MaxSendMsgSize(workerMaxMsgSize))

	return pyBin, pyPath, routerAddr
}

func envWithoutCUDA(baseEnv []string) []string {
	out := make([]string, 0, len(baseEnv)+1)
	for _, kv := range baseEnv {
		if !strings.HasPrefix(kv, "CUDA_VISIBLE_DEVICES=") {
			out = append(out, kv)
		}
	}
	return append(out, "CUDA_VISIBLE_DEVICES=")
}

func TestTensorWorker_RemoteFrontendParity(t *testing.T) {
	pyBin, pyPath, routerAddr := startRouterWithRealWorker(t, "import vxpu.remote, transformers")
	ctx := t.Context()

	refFile := filepath.Join(t.TempDir(), "ref.pt")
	reqDevice := os.Getenv("VXPU_TEST_DEVICE")

	const refScript = `
import sys, torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ref_path, req_device = sys.argv[1], sys.argv[2]
dev = "cuda" if (req_device == "cuda" or (req_device == "" and torch.cuda.is_available())) else "cpu"
if req_device == "cuda":
    assert torch.cuda.is_available(), "VXPU_TEST_DEVICE=cuda but torch.cuda.is_available() is False"
card = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"

torch.manual_seed(0)
mlp = torch.nn.Sequential(
    torch.nn.Linear(32, 64),
    torch.nn.SiLU(),
    torch.nn.Linear(64, 16),
).eval()
mlp_x = torch.randn((4, 32), dtype=torch.float32)

cfg = Qwen2Config(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=2,
)
hf = Qwen2ForCausalLM(cfg).eval()
hf_ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)

mlp_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
hf_state = {k: v.detach().cpu().clone() for k, v in hf.state_dict().items()}

def quant_int8(w):
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
    return q, scale

def quant_int4(w):
    g = w.reshape(w.shape[0], -1, 8)
    scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = (torch.clamp(torch.round(g / scale), -8, 7).to(torch.int16) + 8).to(torch.uint8)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).reshape(w.shape[0], -1)
    return packed, scale.squeeze(-1)

mlp.to(dev)
hf.to(dev)
with torch.no_grad():
    mlp_out = mlp(mlp_x.to(dev)).cpu()
    hf_logits = hf(hf_ids.to(dev)).logits.cpu()
    q8, s8 = quant_int8(mlp[0].weight.detach())
    q4, s4 = quant_int4(mlp[0].weight.detach())
    dq_w = q8.float() * s8
    q_mlp_out = torch.nn.functional.linear(mlp_x.to(dev), dq_w, mlp[0].bias.detach()).cpu()

torch.save({
    "dev": dev,
    "card": card,
    "mlp_state": mlp_state,
    "mlp_x": mlp_x,
    "hf_cfg": cfg.to_dict(),
    "hf_state": hf_state,
    "hf_ids": hf_ids,
    "mlp_out": mlp_out,
    "hf_logits": hf_logits,
    "q8": q8.cpu(),
    "s8": s8.cpu(),
    "q4": q4.cpu(),
    "s4": s4.cpu(),
    "q_mlp_out": q_mlp_out,
}, ref_path)
print(f"LOCAL_REF device={dev} card={card!r}")
`

	const remoteScript = `
import sys, torch, vxpu
from transformers import Qwen2Config, Qwen2ForCausalLM

ref_path, router_addr, req_device = sys.argv[1], sys.argv[2], sys.argv[3]
assert not torch.cuda.is_available(), "remote client must have no local CUDA visible"

ref = torch.load(ref_path, map_location="cpu", weights_only=False)
mlp = torch.nn.Sequential(
    torch.nn.Linear(32, 64),
    torch.nn.SiLU(),
    torch.nn.Linear(64, 16),
).eval()
mlp.load_state_dict(ref["mlp_state"])
hf = Qwen2ForCausalLM(Qwen2Config(**ref["hf_cfg"])).eval()
hf.load_state_dict(ref["hf_state"])

def quant_int8(w):
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
    return q, scale

def quant_int4(w):
    g = w.reshape(w.shape[0], -1, 8)
    scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = (torch.clamp(torch.round(g / scale), -8, 7).to(torch.int16) + 8).to(torch.uint8)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).reshape(w.shape[0], -1)
    return packed, scale.squeeze(-1)

with vxpu.remote.enable(router=router_addr, device=req_device) as sess:
    assert torch.cuda.is_available(), "torch.cuda.is_available() should be True while enabled"
    if req_device == "cuda":
        assert sess.remote_device.startswith("cuda:"), f"unexpected remote_device={sess.remote_device}"
    mlp.to("cuda")
    hf.to("cuda")
    assert all(isinstance(p, vxpu.remote.RemoteTensor) for p in mlp.parameters())
    assert all(isinstance(p, vxpu.remote.RemoteTensor) for p in hf.parameters())
    with torch.no_grad():
        mlp_out = mlp(ref["mlp_x"].to("cuda"))
        hf_logits = hf(ref["hf_ids"].to("cuda")).logits
        q8, s8 = quant_int8(mlp[0].weight.detach())
        q4, s4 = quant_int4(mlp[0].weight.detach())
        dq_w = q8.float() * s8
        q_mlp_out = torch.nn.functional.linear(ref["mlp_x"].to("cuda"), dq_w, mlp[0].bias.detach())
    assert isinstance(mlp_out, vxpu.remote.RemoteTensor)
    assert isinstance(hf_logits, vxpu.remote.RemoteTensor)
    got_mlp = mlp_out.cpu()
    got_hf = hf_logits.cpu()
    got_q8, got_s8 = q8.cpu(), s8.cpu()
    got_q4, got_s4 = q4.cpu(), s4.cpu()
    got_q_mlp = q_mlp_out.cpu()
    remote_dev = sess.remote_device

assert not torch.cuda.is_available(), "torch.cuda.is_available() must restore after disable()"

mlp_diff = (got_mlp - ref["mlp_out"]).abs().max().item()
hf_diff = (got_hf - ref["hf_logits"]).abs().max().item()
q_mlp_diff = (got_q_mlp - ref["q_mlp_out"]).abs().max().item()
q8_exact = bool(torch.equal(got_q8, ref["q8"]))
q4_exact = bool(torch.equal(got_q4, ref["q4"]))
s8_diff = (got_s8 - ref["s8"]).abs().max().item()
s4_diff = (got_s4 - ref["s4"]).abs().max().item()

print(
    f"REMOTE_PARITY ref_card={ref['card']!r} worker_device={remote_dev} "
    f"mlp_max_diff={mlp_diff:.3e} qwen2_max_diff={hf_diff:.3e} q_linear_max_diff={q_mlp_diff:.3e} "
    f"int8_exact={q8_exact} int8_scale_diff={s8_diff:.3e} int4_packed_exact={q4_exact} int4_scale_diff={s4_diff:.3e}"
)
assert mlp_diff <= 1e-5, f"mlp_diff={mlp_diff}"
assert hf_diff <= 1e-5, f"hf_diff={hf_diff}"
assert q_mlp_diff <= 1e-5, f"q_mlp_diff={q_mlp_diff}"
assert q8_exact, "INT8 quantized weights did not match local reference"
assert q4_exact, "INT4 packed quantized weights did not match local reference"
assert s8_diff <= 1e-6, f"s8_diff={s8_diff}"
assert s4_diff <= 1e-6, f"s4_diff={s4_diff}"
`

	baseEnv := append(os.Environ(), "PYTHONPATH="+pyPath, "PYTHONDONTWRITEBYTECODE=1")

	refCmd := exec.CommandContext(ctx, pyBin, "-c", refScript, refFile, reqDevice)
	refCmd.Env = baseEnv
	refOut, err := refCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("local reference script failed: %v\n%s", err, string(refOut))
	}
	t.Logf("%s", strings.TrimSpace(string(refOut)))

	// Hide local GPUs from the client process so it behaves like a CPU-only notebook
	// communicating exclusively with vxpu-router -> vxpu-agent -> worker.
	remCmd := exec.CommandContext(ctx, pyBin, "-c", remoteScript, refFile, routerAddr, reqDevice)
	remCmd.Env = envWithoutCUDA(baseEnv)
	remOut, err := remCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("remote passthrough script failed: %v\n%s", err, string(remOut))
	}
	t.Logf("%s", strings.TrimSpace(string(remOut)))
}

func TestTensorWorker_TorchAoQuantizationParity(t *testing.T) {
	pyBin, pyPath, routerAddr := startRouterWithRealWorker(t, "import vxpu.remote, transformers, torchao")
	ctx := t.Context()

	tmpDir := t.TempDir()
	srcDir := filepath.Join(tmpDir, "src")
	refFile := filepath.Join(tmpDir, "ref.pt")
	outDir := filepath.Join(tmpDir, "quantized")
	reqDevice := os.Getenv("VXPU_TEST_DEVICE")

	const localRefScript = `
import os, sys, torch
from torchao.quantization import Int8Tensor, Int8WeightOnlyConfig
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM, TorchAoConfig

os.environ["USE_HUB_KERNELS"] = "0"
src_dir, ref_path, req_device = sys.argv[1], sys.argv[2], sys.argv[3]
dev = "cuda" if (req_device == "cuda" or (req_device == "" and torch.cuda.is_available())) else "cpu"
if req_device == "cuda":
    assert torch.cuda.is_available(), "VXPU_TEST_DEVICE=cuda but torch.cuda.is_available() is False"
card = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"

torch.manual_seed(0)
cfg = Qwen2Config(
    vocab_size=64,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
)
Qwen2ForCausalLM(cfg).to(torch.bfloat16).eval().save_pretrained(src_dir)

ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
quantization_config = TorchAoConfig(Int8WeightOnlyConfig())
model = AutoModelForCausalLM.from_pretrained(
    src_dir,
    dtype=torch.bfloat16,
    device_map=dev,
    quantization_config=quantization_config,
).eval()

with torch.no_grad():
    logits = model(ids.to(dev)).logits.cpu()
    gen_ids = model.generate(ids.to(dev), max_new_tokens=8, do_sample=False).cpu()

quant_weights = {}
for name, mod in model.named_modules():
    w = getattr(mod, "weight", None)
    if isinstance(w, Int8Tensor):
        quant_weights[name] = (w.qdata.detach().cpu(), w.scale.detach().cpu())
assert len(quant_weights) == 14, f"expected 14 quantized linear layers, got {len(quant_weights)}"

torch.save({
    "dev": dev,
    "card": card,
    "ids": ids,
    "logits": logits,
    "gen_ids": gen_ids,
    "quant_weights": quant_weights,
}, ref_path)
print(f"LOCAL_TORCHAO_REF device={dev} card={card!r} quantized_layers={len(quant_weights)} tokens={gen_ids.tolist()}")
`

	const remoteQuantScript = `
import os, sys, torch, vxpu
from torchao.quantization import Int8Tensor, Int8WeightOnlyConfig
from transformers import AutoModelForCausalLM, TorchAoConfig

src_dir, ref_path, out_dir, router_addr, req_device = sys.argv[1:6]
assert not torch.cuda.is_available(), "remote client must have no local CUDA visible"
ref = torch.load(ref_path, map_location="cpu", weights_only=False)
ids = ref["ids"]

with vxpu.remote.enable(router=router_addr, device=req_device) as sess:
    assert torch.cuda.is_available(), "torch.cuda.is_available() should be True while enabled"
    if req_device == "cuda":
        assert sess.remote_device.startswith("cuda:"), f"unexpected remote_device={sess.remote_device}"
    quantization_config = TorchAoConfig(Int8WeightOnlyConfig())
    model = AutoModelForCausalLM.from_pretrained(
        src_dir,
        dtype=torch.bfloat16,
        device_map="cuda",
        quantization_config=quantization_config,
    ).eval()

    remote_layers = 0
    for _, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if isinstance(w, Int8Tensor):
            assert isinstance(w.qdata, vxpu.remote.RemoteTensor), "qdata must live on remote worker"
            assert isinstance(w.scale, vxpu.remote.RemoteTensor), "scale must live on remote worker"
            remote_layers += 1
    assert remote_layers == len(ref["quant_weights"]), f"remote_layers={remote_layers}"

    with torch.no_grad():
        rem_logits = model(ids.to("cuda")).logits.cpu()
        rem_gen = model.generate(ids.to("cuda"), max_new_tokens=8, do_sample=False).cpu()

    model.cpu()
    model.save_pretrained(out_dir)
    remote_dev = sess.remote_device

assert not torch.cuda.is_available(), "torch.cuda.is_available() must restore after disable()"
assert os.path.exists(os.path.join(out_dir, "model.safetensors")), "missing model.safetensors"
assert os.path.exists(os.path.join(out_dir, "config.json")), "missing config.json"

reloaded = AutoModelForCausalLM.from_pretrained(out_dir, dtype=torch.bfloat16, device_map="cpu").eval()
with torch.no_grad():
    rel_gen = reloaded.generate(ids, max_new_tokens=8, do_sample=False)

all_qdata_exact = True
max_scale_diff = 0.0
checked = 0
for name, mod in reloaded.named_modules():
    w = getattr(mod, "weight", None)
    if isinstance(w, Int8Tensor):
        ref_q, ref_s = ref["quant_weights"][name]
        if not torch.equal(w.qdata, ref_q):
            all_qdata_exact = False
        max_scale_diff = max(max_scale_diff, (w.scale.float() - ref_s.float()).abs().max().item())
        checked += 1
assert checked == len(ref["quant_weights"]), f"checked={checked}"

logits_diff = (rem_logits.float() - ref["logits"].float()).abs().max().item()
greedy_match = bool(torch.equal(rem_gen, ref["gen_ids"]))
reload_match = bool(torch.equal(rel_gen, ref["gen_ids"]))

print(
    f"TORCHAO_PARITY ref_card={ref['card']!r} worker_device={remote_dev} "
    f"quantized_layers={checked} qdata_exact={all_qdata_exact} "
    f"scale_max_diff={max_scale_diff:.3e} logits_max_diff={logits_diff:.3e} "
    f"greedy_match={greedy_match} reload_match={reload_match} tokens={rem_gen.tolist()}"
)
assert all_qdata_exact, "remote INT8 qdata did not match local reference"
assert max_scale_diff <= 1e-6, f"max_scale_diff={max_scale_diff}"
assert logits_diff <= 1e-3, f"logits_diff={logits_diff}"
assert greedy_match, f"remote greedy tokens {rem_gen.tolist()} != local {ref['gen_ids'].tolist()}"
assert reload_match, f"reloaded greedy tokens {rel_gen.tolist()} != local {ref['gen_ids'].tolist()}"
`

	baseEnv := append(os.Environ(), "PYTHONPATH="+pyPath, "PYTHONDONTWRITEBYTECODE=1")

	refCmd := exec.CommandContext(ctx, pyBin, "-c", localRefScript, srcDir, refFile, reqDevice)
	refCmd.Env = baseEnv
	refOut, err := refCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("local TorchAO reference script failed: %v\n%s", err, string(refOut))
	}
	t.Logf("%s", strings.TrimSpace(string(refOut)))

	remCmd := exec.CommandContext(ctx, pyBin, "-c", remoteQuantScript, srcDir, refFile, outDir, routerAddr, reqDevice)
	remCmd.Env = envWithoutCUDA(baseEnv)
	remOut, err := remCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("remote TorchAO quantization script failed: %v\n%s", err, string(remOut))
	}
	t.Logf("%s", strings.TrimSpace(string(remOut)))
}

func TestTensorWorker_GetSessionStats_RoutingAndEviction(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)

	now := time.Date(2026, 12, 16, 12, 0, 0, 0, time.UTC)
	routerSrv := NewServer(nil, "", "", "")
	t.Cleanup(func() { _ = routerSrv.Close() })
	routerSrv.workerSessionNow = func() time.Time { return now }

	// Interactive session: touches lastUsed and evicts on backend NotFound.
	worker.mu.Lock()
	worker.statsResp["int-1"] = &pb.GetSessionStatsResponse{
		SessionId:     "int-1",
		Device:        "cuda:0",
		LiveTensors:   4,
		LiveFunctions: 1,
		Functions:     []*pb.FunctionStatsInfo{{Handle: 1, Name: "rmsnorm", CallCount: 3, TotalMs: 1.5, MeanMs: 0.5, LastMs: 0.4}},
	}
	worker.mu.Unlock()
	routerSrv.workerSessions.Put("int-1", &workerSession{endpoint: workerAddr, device: "cuda:0"})

	now = now.Add(45 * time.Second)
	resp, err := routerSrv.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: "int-1"})
	if err != nil || resp.GetLiveTensors() != 4 || len(resp.GetFunctions()) != 1 {
		t.Fatalf("GetSessionStats(interactive) = (%+v, %v)", resp, err)
	}
	if tracked, ok := routerSrv.workerSessions.Get("int-1"); !ok || !tracked.lastUsed().Equal(now) {
		t.Fatalf("expected interactive session lastUsed = %v, got ok=%v tracked=%+v", now, ok, tracked)
	}
	worker.setNextError("GetSessionStats", status.Error(codes.NotFound, "expired"))
	if _, err := routerSrv.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: "int-1"}); status.Code(err) != codes.NotFound {
		t.Fatalf("expected NotFound from expired interactive session, got %v", err)
	}
	if _, ok := routerSrv.workerSessions.Get("int-1"); ok {
		t.Errorf("expected backend NotFound to evict interactive session")
	}

	// Routed serving session ("modelKey:backendSessionID"): dispatches directly
	// to serving executor, preserves routed SessionId, and clears lastSessionID on NotFound.
	worker.mu.Lock()
	worker.statsResp["eng-1"] = &pb.GetSessionStatsResponse{
		SessionId:     "eng-1",
		Device:        "cuda:0",
		LiveTensors:   18,
		LiveFunctions: 2,
		Functions: []*pb.FunctionStatsInfo{
			{Handle: 1, Name: "prefill", CallCount: 1, TotalMs: 14.0, MeanMs: 14.0, LastMs: 14.0},
			{Handle: 2, Name: "decode", CallCount: 10, TotalMs: 42.0, MeanMs: 4.2, LastMs: 4.1},
		},
	}
	worker.mu.Unlock()
	routerSrv.mu.Lock()
	routerSrv.modelEndpoint["model-key"] = workerAddr
	routerSrv.models["model-key"] = modelState{standing: standingPassed}
	routerSrv.mu.Unlock()
	routerSrv.recordInstanceSession("model-key", "eng-1")

	routedSID := "model-key:eng-1"
	servingResp, err := routerSrv.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: routedSID})
	if err != nil || servingResp.GetSessionId() != routedSID || len(servingResp.GetFunctions()) != 2 {
		t.Fatalf("GetSessionStats(serving) = (%+v, %v)", servingResp, err)
	}

	worker.mu.Lock()
	delete(worker.statsResp, "eng-1")
	worker.mu.Unlock()
	if _, err := routerSrv.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: routedSID}); status.Code(err) != codes.NotFound {
		t.Fatalf("expected NotFound for closed serving session, got %v", err)
	}
	if got := routerSrv.instanceSessionIDs("model-key"); len(got) != 0 {
		t.Errorf("expected evicted serving session to be removed, got %v", got)
	}
}

func TestTensorWorker_LoRAFineTuningParity(t *testing.T) {
	ms := startFakeModelstoreForWeights(t, make(map[string]weightstore.Manifest), make(map[string][]byte))
	pyBin, pyPath, routerAddr := startRouterWithRealWorkerAndStore(t, "import vxpu.remote, transformers", ms.URL)
	ctx := t.Context()

	tmpDir := t.TempDir()
	srcDir := filepath.Join(tmpDir, "src")
	refFile := filepath.Join(tmpDir, "ref.pt")
	reqDevice := os.Getenv("VXPU_TEST_DEVICE")
	const artifactRef = "local/tiny-qwen2-lora:main"

	const loraHelpers = `
import math, torch, torch.nn as nn, torch.nn.functional as F

class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16.0, generator=None):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        device = base.weight.device
        a_init = torch.empty((rank, base.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=generator)
        self.lora_a = nn.Parameter(a_init.to(device))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, rank), device=device, dtype=torch.float32))
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)

def attach_lora(model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=8, alpha=16.0, seed=42):
    for p in model.parameters():
        p.requires_grad_(False)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    replaced = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in targets:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, LoRALinear(mod, rank=rank, alpha=alpha, generator=gen))
            replaced += 1
    return replaced

def merge_lora(model):
    merged = 0
    with torch.no_grad():
        for name, mod in list(model.named_modules()):
            if isinstance(mod, LoRALinear):
                delta = (mod.lora_b.detach() @ mod.lora_a.detach()) * mod.scale
                merged_w = mod.base.weight.detach() + delta.to(mod.base.weight.dtype)
                mod.base.weight = nn.Parameter(merged_w, requires_grad=False)
                parent_name, _, attr = name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                setattr(parent, attr, mod.base)
                merged += 1
    return merged

def run_lora_finetune(model, batch_ids, batch_mask, batch_labels, prompt_ids, device, math_sdpa=False):
    import contextlib
    sdpa_ctx = (
        (lambda: torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH))
        if math_sdpa
        else contextlib.nullcontext
    )
    model.config.use_cache = False
    n_lora = attach_lora(model)
    assert n_lora == 8, f"expected 8 LoRA layers, got {n_lora}"
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=5e-3, weight_decay=0.01)
    ids_dev = batch_ids.to(device)
    mask_dev = batch_mask.to(device)
    labels_dev = batch_labels.to(device)
    losses = []
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        with sdpa_ctx():
            loss = model(input_ids=ids_dev, attention_mask=mask_dev, labels=labels_dev).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"loss did not decrease: {losses}"

    assert merge_lora(model) == n_lora
    model.config.use_cache = True
    model.eval()
    with torch.no_grad():
        with sdpa_ctx():
            gen_ids = model.generate(prompt_ids.to(device), max_new_tokens=6, do_sample=False).cpu()
    return n_lora, losses, gen_ids
`

	localRefScript := loraHelpers + `
import os, sys
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

os.environ["USE_HUB_KERNELS"] = "0"
src_dir, ref_path, req_device = sys.argv[1], sys.argv[2], sys.argv[3]
dev = "cuda" if (req_device == "cuda" or (req_device == "" and torch.cuda.is_available())) else "cpu"
if req_device == "cuda":
    assert torch.cuda.is_available(), "VXPU_TEST_DEVICE=cuda but torch.cuda.is_available() is False"
card = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"

torch.manual_seed(0)
cfg = Qwen2Config(
    vocab_size=64,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    tie_word_embeddings=True,
)
Qwen2ForCausalLM(cfg).to(torch.bfloat16).eval().save_pretrained(src_dir)

batch_ids = torch.tensor(
    [[1, 5, 9, 13, 19, 23, 27, 31], [1, 7, 11, 15, 21, 25, 0, 0]],
    dtype=torch.long,
)
batch_mask = torch.tensor(
    [[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0, 0]],
    dtype=torch.long,
)
batch_labels = torch.tensor(
    [[-100, -100, -100, 13, 19, 23, 27, 31], [-100, -100, -100, 15, 21, 25, -100, -100]],
    dtype=torch.long,
)
prompt_ids = batch_ids[:1, :4]

model = AutoModelForCausalLM.from_pretrained(src_dir, dtype=torch.bfloat16, device_map=dev)
n_lora, losses, gen_ids = run_lora_finetune(
    model, batch_ids, batch_mask, batch_labels, prompt_ids, device=dev, math_sdpa=True
)

weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
torch.save({
    "dev": dev,
    "card": card,
    "batch_ids": batch_ids,
    "batch_mask": batch_mask,
    "batch_labels": batch_labels,
    "prompt_ids": prompt_ids,
    "losses": losses,
    "weights": weights,
    "gen_ids": gen_ids,
}, ref_path)
print(
    f"LOCAL_LORA_REF device={dev} card={card!r} lora_layers={n_lora} "
    f"loss={losses[0]:.4f}->{losses[-1]:.4f} tokens={gen_ids.tolist()}"
)
`

	remoteFinetuneScript := loraHelpers + `
import pathlib, sys, tempfile, vxpu
from transformers import AutoModelForCausalLM

src_dir, ref_path, router_addr, req_device, artifact_ref = sys.argv[1:6]
assert not torch.cuda.is_available(), "remote client must have no local CUDA visible"
ref = torch.load(ref_path, map_location="cpu", weights_only=False)

with vxpu.remote.enable(router=router_addr, device=req_device) as sess:
    assert torch.cuda.is_available(), "torch.cuda.is_available() should be True while enabled"
    if req_device == "cuda":
        assert sess.remote_device.startswith("cuda:"), f"unexpected remote_device={sess.remote_device}"
    remote_dev = sess.remote_device

    model = AutoModelForCausalLM.from_pretrained(src_dir, dtype=torch.bfloat16, device_map="cuda")
    assert isinstance(model.model.layers[0].self_attn.q_proj.weight, vxpu.remote.RemoteTensor)
    n_lora, rem_losses, rem_gen = run_lora_finetune(
        model, ref["batch_ids"], ref["batch_mask"], ref["batch_labels"], ref["prompt_ids"], device="cuda"
    )
    model_config = model.config

    rem_weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    export_tensors = {k: v.detach() for k, v in model.state_dict().items()}
    if getattr(model_config, "tie_word_embeddings", False):
        export_tensors.pop("lm_head.weight", None)
    with tempfile.TemporaryDirectory() as meta_dir:
        model_config.save_pretrained(meta_dir)
        if model.generation_config is not None:
            model.generation_config.save_pretrained(meta_dir)
        meta_root = pathlib.Path(meta_dir)
        metadata_files = {
            p.relative_to(meta_root).as_posix(): p.read_bytes()
            for p in sorted(meta_root.rglob("*"))
            if p.is_file()
        }
    saved = vxpu.remote.save_model_weights(
        artifact_ref,
        export_tensors,
        files=metadata_files,
        safetensors_metadata={"format": "pt", "base_model": "tiny-qwen2", "lora_rank": "8"},
    )
    assert saved.artifact == artifact_ref, f"unexpected artifact={saved.artifact}"
    assert saved.tensor_count == len(export_tensors), f"tensor_count={saved.tensor_count}"
    assert len(saved.commit) == 64, f"unexpected commit={saved.commit}"
    assert saved.weights_bytes > 0, f"weights_bytes={saved.weights_bytes}"

assert not torch.cuda.is_available(), "torch.cuda.is_available() must restore after disable()"

# Reload published artifact from modelstore in a fresh session and verify generation.
with vxpu.remote.enable(router=router_addr, device=req_device):
    loaded = vxpu.remote.load_model_weights(saved.artifact)
    assert len(loaded) == len(export_tensors), f"loaded={len(loaded)} != {len(export_tensors)}"
    with torch.device("meta"):
        reloaded = AutoModelForCausalLM.from_config(model_config, dtype=torch.bfloat16)
    reloaded.load_state_dict(loaded, strict=False, assign=True)
    reloaded.tie_weights()
    reloaded.model.rotary_emb = type(reloaded.model.rotary_emb)(reloaded.config).to("cuda")
    reloaded.eval()
    with torch.no_grad():
        reloaded_gen = reloaded.generate(ref["prompt_ids"].to("cuda"), max_new_tokens=6, do_sample=False).cpu()

assert not torch.cuda.is_available(), "torch.cuda.is_available() must restore after second disable()"

max_loss_diff = max(abs(a - b) for a, b in zip(rem_losses, ref["losses"]))
max_weight_diff = 0.0
for name, ref_w in ref["weights"].items():
    diff = (rem_weights[name].float() - ref_w.float()).abs().max().item()
    max_weight_diff = max(max_weight_diff, diff)
greedy_match = bool(torch.equal(rem_gen, ref["gen_ids"]))
reload_match = bool(torch.equal(reloaded_gen, ref["gen_ids"]))

print(
    f"LORA_PARITY ref_card={ref['card']!r} worker_device={remote_dev} "
    f"lora_layers={n_lora} loss={rem_losses[0]:.4f}->{rem_losses[-1]:.4f} "
    f"loss_max_diff={max_loss_diff:.3e} weight_max_diff={max_weight_diff:.3e} "
    f"greedy_match={greedy_match} reload_match={reload_match} "
    f"artifact={saved.artifact} commit={saved.commit[:12]} weights_bytes={saved.weights_bytes}"
)
assert max_loss_diff <= 1e-2, f"max_loss_diff={max_loss_diff}"
assert max_weight_diff <= 2e-2, f"max_weight_diff={max_weight_diff}"
assert greedy_match, f"remote greedy tokens {rem_gen.tolist()} != local {ref['gen_ids'].tolist()}"
assert reload_match, f"reloaded greedy tokens {reloaded_gen.tolist()} != local {ref['gen_ids'].tolist()}"
`

	baseEnv := append(os.Environ(), "PYTHONPATH="+pyPath, "PYTHONDONTWRITEBYTECODE=1")

	refCmd := exec.CommandContext(ctx, pyBin, "-c", localRefScript, srcDir, refFile, reqDevice)
	refCmd.Env = baseEnv
	refOut, err := refCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("local LoRA reference script failed: %v\n%s", err, string(refOut))
	}
	t.Logf("%s", strings.TrimSpace(string(refOut)))

	remCmd := exec.CommandContext(ctx, pyBin, "-c", remoteFinetuneScript, srcDir, refFile, routerAddr, reqDevice, artifactRef)
	remCmd.Env = envWithoutCUDA(baseEnv)
	remOut, err := remCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("remote LoRA fine-tuning script failed: %v\n%s", err, string(remOut))
	}
	t.Logf("%s", strings.TrimSpace(string(remOut)))

	// Verify modelstore published a valid weights artifact with metadata files so vxpu ask can serve it.
	ws := weightstore.New(ms.URL)
	commit, err := ws.ResolveCommit(ctx, "local/tiny-qwen2-lora", "main")
	if err != nil || len(commit) != 64 {
		t.Fatalf("ResolveCommit(local/tiny-qwen2-lora, main) = (%q, %v), want 64-char commit", commit, err)
	}
	manifest, err := ws.GetManifest(ctx, "local/tiny-qwen2-lora", commit)
	if err != nil {
		t.Fatalf("GetManifest: %v", err)
	}
	if manifest.ArtifactType != weightstore.ArtifactWeights {
		t.Fatalf("published artifactType = %q, want %q", manifest.ArtifactType, weightstore.ArtifactWeights)
	}
	titles := make(map[string]bool, len(manifest.Layers))
	for _, layer := range manifest.Layers {
		titles[layer.Annotations[weightstore.AnnotationTitle]] = true
	}
	for _, want := range []string{"config.json", "generation_config.json", "model.safetensors"} {
		if !titles[want] {
			t.Fatalf("published manifest missing layer %q (got %v)", want, titles)
		}
	}
}

func TestTensorWorker_ColocateAndDirectServingSession(t *testing.T) {
	ctx := t.Context()
	const (
		namespace  = "test-ns"
		modelKey   = "deadbeef00112233445566778899aabb"
		modelName  = "org/live-model"
		managedSID = "serving-sess-1"
	)

	h := newMultiPodWorkerHarness(t, nil)
	servingPod := executorPodName(modelKey)
	servingInst := h.ensurePodInstance(servingPod)
	servingInst.worker.addManagedSession("engine-model", "cuda:0", nil)
	servingInst.worker.addManagedSession(managedSID, "cuda:0", map[uint64]fakeTensor{
		1: {shape: []int64{2}, dtype: "float32", data: encodeFloat32Slice([]float32{3, 4})},
	})
	if _, err := h.clientset.CoreV1().Pods(namespace).Create(ctx, &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: servingPod, Namespace: namespace},
	}, metav1.CreateOptions{}); err != nil {
		t.Fatalf("create serving pod: %v", err)
	}

	dynClient := newFakeWorkerSessionDynamicClient()
	store := newWorkerSessionStore(dynClient, namespace)

	srv := NewServer(h.clientset, namespace, "test-image", "nvidia-l4")
	srv.agentDialer = h.dialer
	srv.UseWorkerSessionClient(dynClient)
	if err := srv.UseWorkerMultiplexPolicy(WorkerMultiplexPolicy{MaxSessionsPerPod: 1, MaxPods: 2}); err != nil {
		t.Fatalf("UseWorkerMultiplexPolicy: %v", err)
	}
	srv.reconciler.mu.Lock()
	inst := srv.reconciler.getOrCreateLocked(modelKey)
	inst.desired = &InstanceDesired{Key: modelKey, Model: modelName, Generation: 1}
	inst.status = InstanceStatus{Phase: InstancePhasePassed}
	inst.endpoint = servingInst.addr
	inst.endpoints = []string{servingInst.addr}
	inst.agentHost = servingInst.podIP
	inst.placement = PlanPlacement("nvidia-l4", 0)
	srv.reconciler.mu.Unlock()
	client := startRouterGRPC(t, srv)

	// 1. Advisory model hint (case-insensitive) places on the ready serving pod even
	// with multiple engine-managed sessions open, persisting its WorkerSession CRD.
	coLoc, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda", Model: "ORG/LIVE-MODEL"})
	if err != nil {
		t.Fatalf("CreateSession(model hint): %v", err)
	}
	if h.instance("vxpu-executor-worker") != nil {
		t.Fatalf("advisory model hint unexpectedly created standalone worker pod")
	}
	cr, err := store.Get(ctx, coLoc.GetSessionId())
	if err != nil {
		t.Fatalf("WorkerSession CR missing: %v", err)
	}
	if cr.Spec.PodName != servingPod || cr.Spec.AgentHost != servingInst.podIP || cr.Spec.Endpoint != servingInst.addr {
		t.Fatalf("WorkerSession CR spec = %+v, want pod=%q agent=%q endpoint=%q", cr.Spec, servingPod, servingInst.podIP, servingInst.addr)
	}

	// 2. When the serving pod is full (1/1 unmanaged), or the hinted model is unserved,
	// CreateSession falls back transparently to standalone worker-pool placement.
	overflow, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda", Model: modelName})
	if err != nil {
		t.Fatalf("CreateSession(overflow fallback): %v", err)
	}
	if sess, ok := srv.workerSessions.Get(overflow.GetSessionId()); !ok || sess.podName != "vxpu-executor-worker" {
		t.Fatalf("overflow session = (%+v, %v), want fallback to vxpu-executor-worker", sess, ok)
	}
	unserved, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cuda", Model: "org/not-served"})
	if err != nil {
		t.Fatalf("CreateSession(unserved fallback): %v", err)
	}
	if sess, ok := srv.workerSessions.Get(unserved.GetSessionId()); !ok || sess.podName == servingPod {
		t.Fatalf("unserved hint unexpectedly placed on serving pod: %+v", sess)
	}

	// Closing the co-located session removes only its tracking and leaves the serving pod running.
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: coLoc.GetSessionId()}); err != nil {
		t.Fatalf("CloseSession(co-located): %v", err)
	}
	if _, err := h.clientset.CoreV1().Pods(namespace).Get(ctx, servingPod, metav1.GetOptions{}); err != nil {
		t.Fatalf("serving pod missing after closing co-located session: %v", err)
	}

	// 3. Routed serving session IDs ("modelKey:backendSessionID") dispatch directly to
	// the serving pod without CreateSession, and CloseSession refuses them.
	routedSID := modelKey + ":" + managedSID
	gotTensor, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: routedSID, Handle: 1})
	if err != nil {
		t.Fatalf("GetTensor(routed serving session): %v", err)
	}
	if vals := decodeFloat32Slice(gotTensor.GetData()); len(vals) != 2 || vals[0] != 3 || vals[1] != 4 {
		t.Fatalf("GetTensor values = %v, want [3 4]", vals)
	}
	putResp, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: routedSID, Shape: []int64{1}, Dtype: "float32", Data: encodeFloat32Slice([]float32{7}),
	})
	if err != nil {
		t.Fatalf("PutTensor(routed serving session): %v", err)
	}
	if _, err := client.FreeTensors(ctx, &pb.FreeTensorsRequest{SessionId: routedSID, Handles: []uint64{putResp.GetTensor().GetHandle()}}); err != nil {
		t.Fatalf("FreeTensors(routed serving session): %v", err)
	}
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: routedSID}); status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("CloseSession(routed serving session) code = %v, want FailedPrecondition", status.Code(err))
	}

	// 4. External serving executors support advisory co-location and reject agent staging with FailedPrecondition.
	extWorker := newFakeTensorWorker()
	extWorker.addManagedSession("ext-1", "cuda:0", nil)
	extAddr := startFakeWorkerServer(t, extWorker)
	extSrv := NewServer(nil, "", "", "")
	extSrv.UseExternalExecutors(ctx, []string{extAddr})
	extSrv.mu.Lock()
	extSrv.keyModel["ext-key"] = modelRef{Model: "org/ext"}
	extSrv.mu.Unlock()
	extSrv.setModelStanding("ext-key", standingPassed, nil)
	extSrv.placedExternally("ext-key", extAddr)
	extClient := startRouterGRPC(t, extSrv)

	extSess, err := extClient.CreateSession(ctx, &pb.CreateSessionRequest{Model: "org/ext"})
	if err != nil {
		t.Fatalf("CreateSession(external model hint): %v", err)
	}
	if _, err := extClient.LoadModelWeights(ctx, &pb.LoadModelWeightsRequest{SessionId: extSess.GetSessionId(), Artifact: "org/ext:main"}); status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("LoadModelWeights(external) code = %v, want FailedPrecondition", status.Code(err))
	}
	if _, err := extClient.LoadCompiledFunction(ctx, &pb.LoadCompiledFunctionRequest{SessionId: "ext-key:ext-1", PackageKey: "decode_pkg"}); status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("LoadCompiledFunction(external serving session) code = %v, want FailedPrecondition", status.Code(err))
	}
}

func TestTensorWorker_RunOpsForwarding(t *testing.T) {
	ctx := t.Context()
	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)

	agentSrv := &fakeAgent{endpoint: workerAddr}
	agentAddr := startAgent(t, agentSrv)

	srv := NewServer(nil, "", "", "")
	srv.UseLocalAgent(agentAddr)
	now := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	srv.workerSessionNow = func() time.Time { return now }
	client := startRouterGRPC(t, srv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cpu"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()

	putA, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sid, Shape: []int64{2}, Dtype: "float32", Data: encodeFloat32Slice([]float32{1, 2}),
	})
	if err != nil {
		t.Fatalf("PutTensor(a): %v", err)
	}
	putB, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sid, Shape: []int64{2}, Dtype: "float32", Data: encodeFloat32Slice([]float32{3, 4}),
	})
	if err != nil {
		t.Fatalf("PutTensor(b): %v", err)
	}

	const hMid uint64 = (1 << 63) | 1
	const hOut uint64 = (1 << 63) | 2
	now = now.Add(5 * time.Minute)
	resp, err := client.RunOps(ctx, &pb.RunOpsRequest{
		SessionId: sid,
		Ops: []*pb.BatchOp{
			{
				Op: "aten.add.Tensor",
				Args: []*pb.OpArg{
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: putA.GetTensor().GetHandle()}},
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: putB.GetTensor().GetHandle()}},
				},
				OutputHandles: []uint64{hMid},
			},
			{
				Op: "aten.add.Tensor",
				Args: []*pb.OpArg{
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: hMid}},
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: putB.GetTensor().GetHandle()}},
				},
				FreeHandles:   []uint64{putA.GetTensor().GetHandle()},
				OutputHandles: []uint64{hOut},
			},
		},
		FreeHandles: []uint64{hMid},
	})
	if err != nil {
		t.Fatalf("RunOps: %v", err)
	}
	if len(resp.GetResults()) != 2 {
		t.Fatalf("len(results) = %d, want 2", len(resp.GetResults()))
	}
	if got := resp.GetResults()[1].GetTensor().GetHandle(); got != hOut {
		t.Fatalf("final handle = %d, want %d", got, hOut)
	}
	afterTouch, ok := srv.workerSessions.Get(sid)
	if !ok || !afterTouch.lastUsed().Equal(now) {
		t.Fatalf("session activity not touched after RunOps: got=%v want=%v ok=%v", afterTouch.lastUsed(), now, ok)
	}

	got, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: hOut})
	if err != nil {
		t.Fatalf("GetTensor(out): %v", err)
	}
	if vals := decodeFloat32Slice(got.GetData()); len(vals) != 2 || vals[0] != 7 || vals[1] != 10 {
		t.Fatalf("GetTensor values = %v, want [7 10]", vals)
	}

	// Missing input handle returns NotFound without evicting the router's session mapping.
	if _, err := client.RunOps(ctx, &pb.RunOpsRequest{
		SessionId: sid,
		Ops: []*pb.BatchOp{{
			Op: "aten.add.Tensor",
			Args: []*pb.OpArg{
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: hMid}},
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: hOut}},
			},
		}},
	}); status.Code(err) != codes.NotFound {
		t.Fatalf("RunOps(missing input) code = %v, want NotFound", status.Code(err))
	}
	if _, ok := srv.workerSessions.Get(sid); !ok {
		t.Fatalf("router evicted session %q on RunOps handle NotFound", sid)
	}
}

func TestTensorWorker_TensorStreamProxy(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()

	worker := newFakeTensorWorker()
	workerAddr := startFakeWorkerServer(t, worker)

	agentSrv := &fakeAgent{endpoint: workerAddr}
	agentAddr := startAgent(t, agentSrv)

	srv := NewServer(nil, "", "", "")
	srv.UseLocalAgent(agentAddr)
	now := time.Date(2026, 12, 20, 12, 0, 0, 0, time.UTC)
	srv.workerSessionNow = func() time.Time { return now }
	client := startRouterGRPC(t, srv)

	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: "cpu"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()

	const (
		hA   uint64 = (1 << 63) + 1
		hB   uint64 = (1 << 63) + 2
		hC   uint64 = (1 << 63) + 3
		hOut uint64 = (1 << 63) + 4
	)

	// Pipeline OpenStream, InternOp, PutTensor, RunOp, RunOpsBatch, FreeHandles, Sync, GetTensor.
	now = now.Add(5 * time.Minute)
	stream, err := client.TensorStream(ctx)
	if err != nil {
		t.Fatalf("TensorStream: %v", err)
	}
	frames := []*pb.StreamRequest{
		{Frame: &pb.StreamRequest_OpenStream{OpenStream: &pb.StreamOpen{SessionId: sid}}},
		{Frame: &pb.StreamRequest_InternOp{InternOp: &pb.StreamInternOp{OpId: 1, OpName: "aten.add.Tensor"}}},
		{Frame: &pb.StreamRequest_PutTensor{PutTensor: &pb.StreamPutTensor{
			Handle: hA, Shape: []int64{3}, Dtype: "float32", Data: encodeFloat32Slice([]float32{1, 2, 3}),
		}}},
		{Frame: &pb.StreamRequest_PutTensor{PutTensor: &pb.StreamPutTensor{
			Handle: hB, Shape: []int64{3}, Dtype: "float32", Data: encodeFloat32Slice([]float32{10, 20, 30}),
		}}},
		{Frame: &pb.StreamRequest_RunOp{RunOp: &pb.StreamRunOp{
			Target: &pb.StreamRunOp_OpId{OpId: 1},
			Args: []*pb.OpArg{
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: hA}},
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: hB}},
			},
			OutputHandles: []uint64{hC},
		}}},
		{Frame: &pb.StreamRequest_RunOpsBatch{RunOpsBatch: &pb.StreamRunOpsBatch{
			Ops: []*pb.StreamRunOp{{
				Target: &pb.StreamRunOp_OpId{OpId: 1},
				Args: []*pb.OpArg{
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: hC}},
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: hA}},
				},
				OutputHandles: []uint64{hOut},
			}},
			FreeHandles: []uint64{hB},
		}}},
		{Frame: &pb.StreamRequest_FreeHandles{FreeHandles: &pb.StreamFreeHandles{Handles: []uint64{hC}}}},
		{Frame: &pb.StreamRequest_Sync{Sync: &pb.StreamSync{RequestId: 41, Wait: proto.Bool(true)}}},
		{Frame: &pb.StreamRequest_GetTensor{GetTensor: &pb.StreamGetTensor{RequestId: 42, Handle: hOut}}},
	}
	for i, f := range frames {
		if err := stream.Send(f); err != nil {
			t.Fatalf("Send(frame %d): %v", i, err)
		}
	}
	if err := stream.CloseSend(); err != nil {
		t.Fatalf("CloseSend: %v", err)
	}

	resp0, err := stream.Recv()
	if err != nil {
		t.Fatalf("Recv(StreamOpened): %v", err)
	}
	opened := resp0.GetStreamOpened()
	if opened == nil || opened.GetSessionId() != sid || opened.GetDevice() != "cpu" {
		t.Fatalf("StreamOpened = %v, want session=%q device=cpu", resp0, sid)
	}

	resp1, err := stream.Recv()
	if err != nil {
		t.Fatalf("Recv(SyncReply): %v", err)
	}
	if syncReply := resp1.GetSyncReply(); syncReply == nil || syncReply.GetRequestId() != 41 {
		t.Fatalf("SyncReply = %v, want request_id=41", resp1)
	}

	resp2, err := stream.Recv()
	if err != nil {
		t.Fatalf("Recv(GetTensorReply): %v", err)
	}
	getReply := resp2.GetGetTensorReply()
	if getReply == nil || getReply.GetRequestId() != 42 || getReply.GetTensor().GetHandle() != hOut {
		t.Fatalf("GetTensorReply = %v, want request_id=42 handle=%d", resp2, hOut)
	}
	gotVals := decodeFloat32Slice(getReply.GetData())
	wantVals := []float32{12, 24, 36}
	for i, want := range wantVals {
		if gotVals[i] != want {
			t.Fatalf("got[%d] = %v, want %v (all=%v)", i, gotVals[i], want, gotVals)
		}
	}
	if resp3, err := stream.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("expected EOF after stream close, got resp=%v err=%v", resp3, err)
	}
	if afterTouch, ok := srv.workerSessions.Get(sid); !ok || !afterTouch.lastUsed().Equal(now) {
		t.Fatalf("session activity not touched after TensorStream: got=%v want=%v ok=%v", afterTouch.lastUsed(), now, ok)
	}

	// Second OpenStream mid-stream is rejected without switching sessions.
	dupOpen, err := client.TensorStream(ctx)
	if err != nil {
		t.Fatalf("TensorStream(dup open): %v", err)
	}
	if err := dupOpen.Send(&pb.StreamRequest{
		Frame: &pb.StreamRequest_OpenStream{OpenStream: &pb.StreamOpen{SessionId: sid}},
	}); err != nil {
		t.Fatalf("Send(OpenStream): %v", err)
	}
	if resp, err := dupOpen.Recv(); err != nil || resp.GetStreamOpened() == nil {
		t.Fatalf("Recv(StreamOpened) = (%v, %v)", resp, err)
	}
	if err := dupOpen.Send(&pb.StreamRequest{
		Frame: &pb.StreamRequest_OpenStream{OpenStream: &pb.StreamOpen{SessionId: "other-session"}},
	}); err != nil {
		t.Fatalf("Send(second OpenStream): %v", err)
	}
	errResp, err := dupOpen.Recv()
	if err != nil {
		t.Fatalf("Recv(dup open ErrorReply): %v", err)
	}
	if er := errResp.GetErrorReply(); er == nil || codes.Code(er.GetCode()) != codes.InvalidArgument || er.GetFrameIndex() != 1 {
		t.Fatalf("dup open ErrorReply = %v, want InvalidArgument at frame 1", errResp)
	}
	if _, err := dupOpen.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("expected EOF after dup open ErrorReply, got %v", err)
	}

	// Routed serving session IDs ("modelKey:backendSessionID") rewrite OpenStream/StreamOpened cleanly.
	worker.addManagedSession("srv-1", "cpu", map[uint64]fakeTensor{
		1: {shape: []int64{2}, dtype: "float32", data: encodeFloat32Slice([]float32{7, 8})},
	})
	srv.mu.Lock()
	srv.keyModel["srv-key"] = modelRef{Model: "org/srv"}
	srv.mu.Unlock()
	srv.setModelStanding("srv-key", standingPassed, nil)
	srv.placedExternally("srv-key", workerAddr)

	servingStream, err := client.TensorStream(ctx)
	if err != nil {
		t.Fatalf("TensorStream(serving): %v", err)
	}
	routedSID := "srv-key:srv-1"
	if err := servingStream.Send(&pb.StreamRequest{
		Frame: &pb.StreamRequest_OpenStream{OpenStream: &pb.StreamOpen{SessionId: routedSID}},
	}); err != nil {
		t.Fatalf("Send(serving OpenStream): %v", err)
	}
	if err := servingStream.Send(&pb.StreamRequest{
		Frame: &pb.StreamRequest_GetTensor{GetTensor: &pb.StreamGetTensor{RequestId: 7, Handle: 1}},
	}); err != nil {
		t.Fatalf("Send(serving GetTensor): %v", err)
	}
	if err := servingStream.CloseSend(); err != nil {
		t.Fatalf("CloseSend(serving): %v", err)
	}
	srvResp0, err := servingStream.Recv()
	if err != nil {
		t.Fatalf("Recv(serving StreamOpened): %v", err)
	}
	if gotSID := srvResp0.GetStreamOpened().GetSessionId(); gotSID != routedSID {
		t.Fatalf("serving StreamOpened.SessionId = %q, want %q", gotSID, routedSID)
	}
	srvResp1, err := servingStream.Recv()
	if err != nil {
		t.Fatalf("Recv(serving GetTensorReply): %v", err)
	}
	if got := decodeFloat32Slice(srvResp1.GetGetTensorReply().GetData()); len(got) != 2 || got[0] != 7 || got[1] != 8 {
		t.Fatalf("serving GetTensor values = %v, want [7 8]", got)
	}
	if _, err := servingStream.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("expected EOF after serving stream close, got %v", err)
	}

	// Non-OpenStream first frame returns ErrorReply(frame_index=0, InvalidArgument) and closes cleanly.
	badFirst, err := client.TensorStream(ctx)
	if err != nil {
		t.Fatalf("TensorStream(bad first): %v", err)
	}
	if err := badFirst.Send(&pb.StreamRequest{
		Frame: &pb.StreamRequest_Sync{Sync: &pb.StreamSync{RequestId: 1}},
	}); err != nil {
		t.Fatalf("Send(bad first): %v", err)
	}
	errResp, err = badFirst.Recv()
	if err != nil {
		t.Fatalf("Recv(bad first): %v", err)
	}
	if er := errResp.GetErrorReply(); er == nil || codes.Code(er.GetCode()) != codes.InvalidArgument || er.GetFrameIndex() != 0 {
		t.Fatalf("bad first ErrorReply = %v, want InvalidArgument at frame 0", errResp)
	}
	if _, err := badFirst.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("expected EOF after ErrorReply, got %v", err)
	}

	// Missing tensor handle mid-stream returns ErrorReply(NotFound) without evicting the session.
	missingStream, err := client.TensorStream(ctx)
	if err != nil {
		t.Fatalf("TensorStream(missing handle): %v", err)
	}
	if err := missingStream.Send(&pb.StreamRequest{
		Frame: &pb.StreamRequest_OpenStream{OpenStream: &pb.StreamOpen{SessionId: sid}},
	}); err != nil {
		t.Fatalf("Send(OpenStream): %v", err)
	}
	if resp, err := missingStream.Recv(); err != nil || resp.GetStreamOpened() == nil {
		t.Fatalf("Recv(StreamOpened) = (%v, %v)", resp, err)
	}
	if err := missingStream.Send(&pb.StreamRequest{
		Frame: &pb.StreamRequest_GetTensor{GetTensor: &pb.StreamGetTensor{RequestId: 99, Handle: hC}},
	}); err != nil {
		t.Fatalf("Send(GetTensor freed): %v", err)
	}
	errResp, err = missingStream.Recv()
	if err != nil {
		t.Fatalf("Recv(ErrorReply): %v", err)
	}
	if er := errResp.GetErrorReply(); er == nil || codes.Code(er.GetCode()) != codes.NotFound || er.GetRequestId() != 99 || er.GetFrameIndex() != 1 {
		t.Fatalf("missing handle ErrorReply = %v, want NotFound req=99 frame=1", errResp)
	}
	if _, err := missingStream.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("expected EOF after mid-stream ErrorReply, got %v", err)
	}
	if _, ok := srv.workerSessions.Get(sid); !ok {
		t.Fatalf("router evicted session %q on mid-stream handle NotFound", sid)
	}

	// Backend session disappearance on frame 0 evicts the stale session from router.
	worker.mu.Lock()
	delete(worker.sessions, sid)
	worker.mu.Unlock()

	staleStream, err := client.TensorStream(ctx)
	if err != nil {
		t.Fatalf("TensorStream(stale): %v", err)
	}
	if err := staleStream.Send(&pb.StreamRequest{
		Frame: &pb.StreamRequest_OpenStream{OpenStream: &pb.StreamOpen{SessionId: sid}},
	}); err != nil {
		t.Fatalf("Send(stale OpenStream): %v", err)
	}
	errResp, err = staleStream.Recv()
	if err != nil {
		t.Fatalf("Recv(stale ErrorReply): %v", err)
	}
	if er := errResp.GetErrorReply(); er == nil || codes.Code(er.GetCode()) != codes.NotFound || er.GetFrameIndex() != 0 {
		t.Fatalf("stale session ErrorReply = %v, want NotFound at frame 0", errResp)
	}
	if _, ok := srv.workerSessions.Get(sid); ok {
		t.Fatalf("router did not evict stale session %q on frame-0 NotFound", sid)
	}
}
