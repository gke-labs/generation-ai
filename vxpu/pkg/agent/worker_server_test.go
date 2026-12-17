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

package agent_test

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/status"

	"github.com/gke-labs/generation-ai/vxpu/internal/testenv"
	"github.com/gke-labs/generation-ai/vxpu/pkg/agent"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/mtls"
	"github.com/gke-labs/generation-ai/vxpu/pkg/pki"
)

func encodeFloat32LE(vals []float32) []byte {
	buf := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return buf
}

func decodeFloat32LE(t *testing.T, buf []byte) []float32 {
	t.Helper()
	if len(buf)%4 != 0 {
		t.Fatalf("float32 buffer length %d is not a multiple of 4", len(buf))
	}
	out := make([]float32, len(buf)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:]))
	}
	return out
}

func startAgentWorker(t *testing.T, tlsDir string) (*agent.Server, string) {
	t.Helper()
	root := testenv.FindGitRoot()
	pyBin := testenv.FindPythonBin(root)

	checkCmd := exec.Command(pyBin, "-c", "import vxpu.server")
	if root != "" {
		checkCmd.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
	}
	if out, err := checkCmd.CombinedOutput(); err != nil {
		t.Skipf("python vxpu.server unavailable: %v (%s)", err, strings.TrimSpace(string(out)))
	}

	procs := agent.DefaultProcesses()
	cfg := procs["executor"]
	cfg.Binary = pyBin
	cfg.Env = append(cfg.Env, testenv.PythonProcessEnv(root)...)
	procs["executor"] = cfg

	s, err := agent.NewServer("", t.TempDir(), nil)
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	s.Host = "127.0.0.1"
	s.TLSDir = tlsDir
	s.Processes = procs

	ctx := t.Context()
	if _, err := s.StartProcess(ctx, &pb.StartProcessRequest{
		Id:      "executor",
		Process: "executor",
	}); err != nil {
		t.Fatalf("StartProcess(executor) failed: %v", err)
	}
	t.Cleanup(func() {
		stopCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		_, _ = s.StopProcess(stopCtx, &pb.StopProcessRequest{Id: "executor"})
	})

	stResp, err := s.GetProcess(ctx, &pb.GetProcessRequest{Id: "executor"})
	if err != nil {
		t.Fatalf("GetProcess: %v", err)
	}
	endpoint := stResp.GetStatus().GetEndpoint()
	if endpoint == "" {
		t.Fatalf("executor published empty endpoint: %+v", stResp.GetStatus())
	}
	return s, endpoint
}

func waitWorkerHealthy(t *testing.T, s *agent.Server, conn *grpc.ClientConn) {
	t.Helper()
	ctx := t.Context()
	healthClient := grpc_health_v1.NewHealthClient(conn)
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		checkCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
		resp, err := healthClient.Check(checkCtx, &grpc_health_v1.HealthCheckRequest{})
		cancel()
		if err == nil && resp.GetStatus() == grpc_health_v1.HealthCheckResponse_SERVING {
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	st, _ := s.GetProcess(ctx, &pb.GetProcessRequest{Id: "executor"})
	t.Fatalf("executor never became SERVING (status=%+v)", st.GetStatus())
}

func TestWorkerServingOverGRPC(t *testing.T) {
	s, endpoint := startAgentWorker(t, "")
	ctx := t.Context()

	conn, err := grpc.NewClient(endpoint, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("dialing executor: %v", err)
	}
	defer conn.Close()
	waitWorkerHealthy(t, s, conn)

	// Re-requesting the unified executor process reuses the single running PID and endpoint.
	firstStatus, err := s.GetProcess(ctx, &pb.GetProcessRequest{Id: "executor"})
	if err != nil {
		t.Fatalf("GetProcess(executor): %v", err)
	}
	reuseResp, err := s.StartProcess(ctx, &pb.StartProcessRequest{
		Id:      "executor",
		Process: "executor",
	})
	if err != nil {
		t.Fatalf("second StartProcess(executor): %v", err)
	}
	if !reuseResp.GetAlreadyRunning() || reuseResp.GetStatus().GetPid() != firstStatus.GetStatus().GetPid() || reuseResp.GetStatus().GetEndpoint() != endpoint {
		t.Fatalf("second StartProcess(executor) = %+v, want AlreadyRunning=true pid=%d endpoint=%q", reuseResp, firstStatus.GetStatus().GetPid(), endpoint)
	}
	listResp, err := s.ListProcesses(ctx, &pb.ListProcessesRequest{})
	if err != nil || len(listResp.GetProcesses()) != 1 {
		t.Fatalf("ListProcesses = (%+v, %v), want 1 unified process", listResp, err)
	}

	// Both TensorWorker and Executor RPCs are served on the same endpoint before any LoadModel call.
	execClient := pb.NewExecutorClient(conn)
	loadState, err := execClient.GetLoad(ctx, &pb.GetLoadRequest{})
	if err != nil {
		t.Fatalf("Executor.GetLoad: %v", err)
	}
	if loadState.GetState() != pb.LoadState_LOAD_STATE_NONE {
		t.Fatalf("Executor.GetLoad state = %v, want LOAD_STATE_NONE", loadState.GetState())
	}

	client := pb.NewTensorWorkerClient(conn)
	reqDevice := os.Getenv("VXPU_TEST_DEVICE")
	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: reqDevice})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sid := sess.GetSessionId()
	if sid == "" {
		t.Fatal("CreateSession returned empty session_id")
	}
	if reqDevice == "cuda" && !strings.HasPrefix(sess.GetDevice(), "cuda:") {
		t.Fatalf("CreateSession device = %q, want cuda:*", sess.GetDevice())
	}
	fmt.Printf("[test] worker session created: id=%s device=%s endpoint=%s\n", sid, sess.GetDevice(), endpoint)

	// 1. Upload A (2x3), W (3x2), and bias B (2x2).
	aVals := []float32{1, 2, 3, 4, 5, 6}
	wVals := []float32{1.0, -2.0, 0.5, 1.5, -1.0, 0.25}
	bVals := []float32{0.5, -0.5, 1.0, 2.0}

	putA, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sid, Shape: []int64{2, 3}, Dtype: "float32", Data: encodeFloat32LE(aVals),
	})
	if err != nil {
		t.Fatalf("PutTensor(A): %v", err)
	}
	putW, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sid, Shape: []int64{3, 2}, Dtype: "float32", Data: encodeFloat32LE(wVals),
	})
	if err != nil {
		t.Fatalf("PutTensor(W): %v", err)
	}
	putB, err := client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: sid, Shape: []int64{2, 2}, Dtype: "float32", Data: encodeFloat32LE(bVals),
	})
	if err != nil {
		t.Fatalf("PutTensor(B): %v", err)
	}

	// 2. Run aten.mm.default(A, W) and aten.add.Tensor(mm, B).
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
	mmHandle := mmResp.GetResult().GetTensor().GetHandle()

	addResp, err := client.RunOp(ctx, &pb.RunOpRequest{
		SessionId: sid,
		Op:        "aten.add.Tensor",
		Args: []*pb.OpArg{
			{Kind: &pb.OpArg_TensorHandle{TensorHandle: mmHandle}},
			{Kind: &pb.OpArg_TensorHandle{TensorHandle: putB.GetTensor().GetHandle()}},
		},
	})
	if err != nil {
		t.Fatalf("RunOp(aten.add.Tensor): %v", err)
	}
	addHandle := addResp.GetResult().GetTensor().GetHandle()

	gotAdd, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: addHandle})
	if err != nil {
		t.Fatalf("GetTensor(add): %v", err)
	}
	addVals := decodeFloat32LE(t, gotAdd.GetData())
	// A @ W + B:
	// row 0: [1*1 + 2*0.5 + 3*(-1) + 0.5, 1*(-2) + 2*1.5 + 3*0.25 - 0.5] = [-0.5, 1.25]
	// row 1: [4*1 + 5*0.5 + 6*(-1) + 1.0, 4*(-2) + 5*1.5 + 6*0.25 + 2.0] = [1.5, 3.0]
	wantAdd := []float32{-0.5, 1.25, 1.5, 3.0}
	for i, want := range wantAdd {
		if math.Abs(float64(addVals[i]-want)) > 1e-5 {
			t.Fatalf("addVals[%d] = %v, want %v (all=%v)", i, addVals[i], want, addVals)
		}
	}
	fmt.Printf("[test] aten.mm + aten.add verified on %s: %v\n", sess.GetDevice(), addVals)

	// 3. Run symmetric int8 quantize + dequantize linear math on W:
	// scale = amax(abs(W)) / 127.0; q = clamp(round(W / scale), -127, 127).to(int8)
	// w_deq = q.to(float32) * scale; y_deq = A @ w_deq
	runTensorOp := func(op string, args []*pb.OpArg, kwargs []*pb.NamedOpArg, freeHandles ...uint64) *pb.TensorMeta {
		t.Helper()
		resp, err := client.RunOp(ctx, &pb.RunOpRequest{
			SessionId: sid, Op: op, Args: args, Kwargs: kwargs, FreeHandles: freeHandles,
		})
		if err != nil {
			t.Fatalf("RunOp(%s): %v", op, err)
		}
		meta := resp.GetResult().GetTensor()
		if meta == nil {
			t.Fatalf("RunOp(%s) did not return a tensor", op)
		}
		return meta
	}

	// Piggyback freeing mmHandle before running the quantization pipeline.
	absW := runTensorOp("aten.abs.default", []*pb.OpArg{
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: putW.GetTensor().GetHandle()}},
	}, nil, mmHandle)
	amaxW := runTensorOp("aten.amax.default", []*pb.OpArg{
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: absW.GetHandle()}},
	}, nil)
	scale := runTensorOp("aten.div.Scalar", []*pb.OpArg{
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: amaxW.GetHandle()}},
		{Kind: &pb.OpArg_FloatVal{FloatVal: 127.0}},
	}, nil)
	qFP := runTensorOp("aten.div.Tensor", []*pb.OpArg{
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: putW.GetTensor().GetHandle()}},
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: scale.GetHandle()}},
	}, nil)
	qRound := runTensorOp("aten.round.default", []*pb.OpArg{
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: qFP.GetHandle()}},
	}, nil)
	qClamp := runTensorOp("aten.clamp.default", []*pb.OpArg{
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: qRound.GetHandle()}},
		{Kind: &pb.OpArg_FloatVal{FloatVal: -127.0}},
		{Kind: &pb.OpArg_FloatVal{FloatVal: 127.0}},
	}, nil)
	qInt8 := runTensorOp("aten._to_copy.default", []*pb.OpArg{
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: qClamp.GetHandle()}},
	}, []*pb.NamedOpArg{
		{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "int8"}}},
	})
	if qInt8.GetDtype() != "int8" {
		t.Fatalf("qInt8 dtype = %q, want int8", qInt8.GetDtype())
	}

	qFloat := runTensorOp("aten._to_copy.default", []*pb.OpArg{
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: qInt8.GetHandle()}},
	}, []*pb.NamedOpArg{
		{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "float32"}}},
	})
	wDeq := runTensorOp("aten.mul.Tensor", []*pb.OpArg{
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: qFloat.GetHandle()}},
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: scale.GetHandle()}},
	}, nil)
	yDeq := runTensorOp("aten.mm.default", []*pb.OpArg{
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: putA.GetTensor().GetHandle()}},
		{Kind: &pb.OpArg_TensorHandle{TensorHandle: wDeq.GetHandle()}},
	}, nil)

	gotDeq, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: yDeq.GetHandle()})
	if err != nil {
		t.Fatalf("GetTensor(yDeq): %v", err)
	}
	deqVals := decodeFloat32LE(t, gotDeq.GetData())
	// Reference A @ W without bias: [-1.0, 1.75, 0.5, 1.0]. Int8 quant error is < 0.1.
	wantMM := []float32{-1.0, 1.75, 0.5, 1.0}
	for i, want := range wantMM {
		if math.Abs(float64(deqVals[i]-want)) > 0.1 {
			t.Fatalf("deqVals[%d] = %v, want within 0.1 of %v (all=%v)", i, deqVals[i], want, deqVals)
		}
	}
	fmt.Printf("[test] symmetric int8 quantize/dequantize matmul verified on %s: %v (fp32 ref=%v)\n",
		sess.GetDevice(), deqVals, wantMM)

	// 4. Verify piggybacked free and explicit batched FreeTensors.
	if _, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: mmHandle}); status.Code(err) != codes.NotFound {
		t.Fatalf("GetTensor on piggybacked-freed handle err = %v, want NotFound", err)
	}
	freeResp, err := client.FreeTensors(ctx, &pb.FreeTensorsRequest{
		SessionId: sid,
		Handles:   []uint64{addHandle, absW.GetHandle(), amaxW.GetHandle(), 99999},
	})
	if err != nil {
		t.Fatalf("FreeTensors: %v", err)
	}
	if freeResp.GetFreedCount() != 3 {
		t.Fatalf("FreeTensors freed_count = %d, want 3", freeResp.GetFreedCount())
	}

	// 5. CloseSession releases remaining handles and is idempotent.
	closeResp, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid})
	if err != nil {
		t.Fatalf("CloseSession: %v", err)
	}
	if closeResp.GetFreedTensors() == 0 {
		t.Fatal("CloseSession freed_tensors = 0, want > 0")
	}
	closeAgain, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sid})
	if err != nil {
		t.Fatalf("CloseSession (idempotent): %v", err)
	}
	if closeAgain.GetFreedTensors() != 0 {
		t.Fatalf("second CloseSession freed_tensors = %d, want 0", closeAgain.GetFreedTensors())
	}
	if _, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sid, Handle: yDeq.GetHandle()}); status.Code(err) != codes.NotFound {
		t.Fatalf("GetTensor after CloseSession err = %v, want NotFound", err)
	}
	fmt.Printf("[test] session closed and cleaned up: freed_tensors=%d\n", closeResp.GetFreedTensors())
}

func TestWorkerServingOverGRPC_MTLS(t *testing.T) {
	ctx := t.Context()
	pkiDir := t.TempDir()
	if err := pki.EnsureDir(ctx, pkiDir, pki.Options{}); err != nil {
		t.Fatalf("pki.EnsureDir: %v", err)
	}

	s, endpoint := startAgentWorker(t, filepath.Join(pkiDir, "agent"))

	coordCreds, err := mtls.LoadCoordinatorClientCredentials(ctx, filepath.Join(pkiDir, "coordinator"))
	if err != nil {
		t.Fatalf("LoadCoordinatorClientCredentials: %v", err)
	}
	coordConn, err := grpc.NewClient(endpoint, grpc.WithTransportCredentials(coordCreds))
	if err != nil {
		t.Fatalf("dialing worker with coordinator mTLS: %v", err)
	}
	defer coordConn.Close()

	// 1. Coordinator mTLS succeeds for Health and TensorWorker RPCs.
	waitWorkerHealthy(t, s, coordConn)
	client := pb.NewTensorWorkerClient(coordConn)
	sess, err := client.CreateSession(ctx, &pb.CreateSessionRequest{})
	if err != nil {
		t.Fatalf("CreateSession over mTLS: %v", err)
	}
	if _, err := client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: sess.GetSessionId()}); err != nil {
		t.Fatalf("CloseSession over mTLS: %v", err)
	}

	callCheck := func(creds credentials.TransportCredentials) error {
		conn, err := grpc.NewClient(endpoint, grpc.WithTransportCredentials(creds))
		if err != nil {
			return err
		}
		defer conn.Close()
		callCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
		defer cancel()
		_, err = grpc_health_v1.NewHealthClient(conn).Check(callCtx, &grpc_health_v1.HealthCheckRequest{})
		return err
	}

	// 2. Plaintext is rejected.
	if err := callCheck(insecure.NewCredentials()); err == nil {
		t.Fatal("plaintext Health.Check succeeded against mTLS worker; want refusal")
	}

	// 3. TLS without client cert is rejected.
	if err := callCheck(credentials.NewTLS(&tls.Config{
		MinVersion:         tls.VersionTLS13,
		InsecureSkipVerify: true,
	})); err == nil {
		t.Fatal("client-certless TLS Health.Check succeeded against mTLS worker; want refusal")
	}

	// 4. CA-signed ClientAuth cert with agent identity is rejected with PermissionDenied.
	caCert, err := os.ReadFile(filepath.Join(pkiDir, "ca", "ca.crt"))
	if err != nil {
		t.Fatalf("reading ca.crt: %v", err)
	}
	caKey, err := os.ReadFile(filepath.Join(pkiDir, "ca", "ca.key"))
	if err != nil {
		t.Fatalf("reading ca.key: %v", err)
	}
	ca, err := pki.ParseKeyPair(caCert, caKey)
	if err != nil {
		t.Fatalf("parsing CA: %v", err)
	}
	wrongLeaf, err := pki.MintLeaf(ca, pki.AgentSPIFFEID(pki.DefaultTrustDomain, pki.DefaultWorkloadNamespace), x509.ExtKeyUsageClientAuth, time.Hour)
	if err != nil {
		t.Fatalf("minting wrong-identity leaf: %v", err)
	}
	wrongPair, err := tls.X509KeyPair(wrongLeaf.CertPEM, wrongLeaf.KeyPEM)
	if err != nil {
		t.Fatalf("loading wrong-identity pair: %v", err)
	}
	wrongErr := callCheck(credentials.NewTLS(&tls.Config{
		MinVersion:         tls.VersionTLS13,
		Certificates:       []tls.Certificate{wrongPair},
		InsecureSkipVerify: true,
	}))
	if status.Code(wrongErr) != codes.PermissionDenied {
		t.Fatalf("wrong-identity Health.Check err = %v (code %v), want PermissionDenied", wrongErr, status.Code(wrongErr))
	}
}
