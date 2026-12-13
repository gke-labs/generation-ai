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
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	stderrors "errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

func TestGetOrStartPod_ExistingRunningPod(t *testing.T) {
	ctx := t.Context()
	modelKey := "test-model-key"
	podName := "vxpu-executor-" + modelKey
	namespace := "test-ns"

	existingPod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      podName,
			Namespace: namespace,
			Labels: map[string]string{
				"app":      "vxpu-executor",
				"model-id": modelKey,
			},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			PodIP: "10.244.1.100",
		},
	}

	clientset := fake.NewSimpleClientset(existingPod)

	s := NewServer(clientset, namespace, "test-image", "")

	ip, err := s.getOrStartPod(ctx, modelKey, nil)
	if err != nil {
		t.Fatalf("getOrStartPod failed: %v", err)
	}

	expectedIP := "10.244.1.100"
	if ip != expectedIP {
		t.Errorf("Expected IP %q, got %q", expectedIP, ip)
	}
}

func TestWrappedSessionIDParsing(t *testing.T) {
	// Let's test splitting the wrapped SessionId we use in Chat
	req := &pb.ChatRequest{
		SessionId: "abcdef123456:session-789",
		Text:      "Hello",
	}

	parts := strings.SplitN(req.SessionId, ":", 2)
	if len(parts) != 2 {
		t.Fatalf("Expected 2 parts, got %d", len(parts))
	}

	modelKey, backendSessionID := parts[0], parts[1]
	if modelKey != "abcdef123456" {
		t.Errorf("Expected modelKey 'abcdef123456', got %q", modelKey)
	}
	if backendSessionID != "session-789" {
		t.Errorf("Expected backendSessionID 'session-789', got %q", backendSessionID)
	}
}

func TestGetPeerKey(t *testing.T) {
	// Test without peer info
	ctx := t.Context()
	key := getPeerKey(ctx)
	if key != "unknown" {
		t.Errorf("Expected 'unknown', got %q", key)
	}

	// Test with fake peer info
	fakePeer := &peer.Peer{
		Addr: fakeAddr{netType: "tcp", addrStr: "127.0.0.1:12345"},
	}
	ctxWithPeer := peer.NewContext(ctx, fakePeer)
	keyWithPeer := getPeerKey(ctxWithPeer)
	if keyWithPeer != "127.0.0.1:12345" {
		t.Errorf("Expected '127.0.0.1:12345', got %q", keyWithPeer)
	}
}

func TestLoadModel_PeerMapping(t *testing.T) {
	manifest := `{"model": "gemma"}`
	h := sha256.Sum256([]byte(manifest))
	expectedKey := hex.EncodeToString(h[:16])

	s := NewServer(nil, "default", "test-image", "")

	fakePeer := &peer.Peer{
		Addr: fakeAddr{netType: "tcp", addrStr: "127.0.0.1:12345"},
	}
	ctx := peer.NewContext(t.Context(), fakePeer)

	peerKey := getPeerKey(ctx)
	s.SetPeerToModel(peerKey, expectedKey)

	mapped, exists := s.GetPeerToModel("127.0.0.1:12345")

	if !exists {
		t.Fatalf("Expected peer mapping to exist")
	}
	if mapped != expectedKey {
		t.Errorf("Expected mapped key %q, got %q", expectedKey, mapped)
	}
}

func TestNewSession_NoModelLoaded(t *testing.T) {
	s := NewServer(nil, "default", "test-image", "")

	ctx := t.Context()
	_, err := s.NewSession(ctx, &pb.NewSessionRequest{})
	if status.Code(err) != codes.FailedPrecondition {
		t.Errorf("NewSession with no model loaded: got %v, want FailedPrecondition", err)
	}

	_, err = s.GetVocab(ctx, &pb.GetVocabRequest{})
	if status.Code(err) != codes.FailedPrecondition {
		t.Errorf("GetVocab with no model loaded: got %v, want FailedPrecondition", err)
	}
}

type fakeAddr struct {
	netType string
	addrStr string
}

func (f fakeAddr) Network() string { return f.netType }
func (f fakeAddr) String() string  { return f.addrStr }

func TestGetOrStartPod_NoPodWithoutPlacement(t *testing.T) {
	// NewSession/Chat must not invent a pod for a model this router has
	// never loaded: its size is unknown, so creation is LoadModel's job.
	s := NewServer(fake.NewSimpleClientset(), "ns", "img", "nvidia-l4")
	_, err := s.getOrStartPod(t.Context(), "unknown-model", nil)
	if !stderrors.Is(err, errNoExecutor) {
		t.Fatalf("expected errNoExecutor, got %v", err)
	}

	peerCtx := peer.NewContext(t.Context(), &peer.Peer{Addr: fakeAddr{"tcp", "10.1.1.1:5"}})
	s.SetPeerToModel("10.1.1.1:5", "unknown-model")
	_, err = s.NewSession(peerCtx, &pb.NewSessionRequest{})
	if status.Code(err) != codes.FailedPrecondition {
		t.Errorf("expected FailedPrecondition from NewSession, got %v", err)
	}
}

func TestGetOrStartPod_RecreatesMismatchedPod(t *testing.T) {
	// An L4-sized pod left over for a model LoadModel now sizes for CPU
	// must be replaced, not reused.
	modelKey := "big-model"
	podName := "vxpu-executor-" + modelKey
	stale := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: podName, Namespace: "ns",
			Annotations: placementAnnotations(PlanPlacement("nvidia-l4", 16_000_000_000), "img", "", false),
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.1"},
	}
	clientset := fake.NewSimpleClientset(stale)
	// The fake API server does not run a scheduler; mark created pods
	// Running so the wait loop returns.
	clientset.PrependReactor("create", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		pod := action.(k8stesting.CreateAction).GetObject().(*corev1.Pod)
		pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.2"}
		return false, nil, nil
	})
	s := NewServer(clientset, "ns", "img", "nvidia-l4")
	s.agentDialer = fakeAgentDialer(t, &fakeAgent{})

	want := PlanPlacement("nvidia-l4", 62_578_686_256) // CPU placement
	ip, err := s.getOrStartPod(t.Context(), modelKey, &want)
	if err != nil {
		t.Fatalf("getOrStartPod: %v", err)
	}
	if ip != "10.0.0.2" {
		t.Errorf("expected the recreated pod's IP, got %q", ip)
	}
	pod, err := clientset.CoreV1().Pods("ns").Get(t.Context(), podName, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !placementMatches(pod, want, "img", "", false) || pod.Spec.NodeSelector != nil {
		t.Errorf("recreated pod should carry the CPU placement, got annotations %v selector %v",
			pod.Annotations, pod.Spec.NodeSelector)
	}

	// A matching pod is reused as is.
	ip, err = s.getOrStartPod(t.Context(), modelKey, &want)
	if err != nil || ip != "10.0.0.2" {
		t.Errorf("matching pod should be reused, got %q %v", ip, err)
	}
	// Legacy pods without annotations are kept.
	legacy := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "x"}}
	if !placementMatches(legacy, want, "img", "", false) {
		t.Error("pods without placement annotations must be kept")
	}
}

func TestGetOrStartPod_PassesStoreToAgent(t *testing.T) {
	markRunning := func(cs *fake.Clientset, ip string) {
		cs.PrependReactor("create", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
			pod := action.(k8stesting.CreateAction).GetObject().(*corev1.Pod)
			pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: ip}
			return false, nil, nil
		})
	}
	want := PlanPlacement("", 1_000_000_000)

	csWithStore := fake.NewSimpleClientset()
	markRunning(csWithStore, "10.0.0.10")
	sWithStore := NewServer(csWithStore, "ns", "img", "")
	sWithStore.UseWeightStore(weightstore.New("http://modelstore.modelstore"))
	if _, err := sWithStore.getOrStartPod(t.Context(), "m-store", &want); err != nil {
		t.Fatalf("getOrStartPod with store: %v", err)
	}
	pod, err := csWithStore.CoreV1().Pods("ns").Get(t.Context(), "vxpu-executor-m-store", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	gotArgs := pod.Spec.Containers[0].Args
	wantArgs := []string{"--host=$(POD_IP)", "--store=http://modelstore.modelstore"}
	if len(gotArgs) != len(wantArgs) || gotArgs[0] != wantArgs[0] || gotArgs[1] != wantArgs[1] {
		t.Errorf("pod args with store = %v, want %v", gotArgs, wantArgs)
	}

	csNoStore := fake.NewSimpleClientset()
	markRunning(csNoStore, "10.0.0.11")
	sNoStore := NewServer(csNoStore, "ns", "img", "")
	if _, err := sNoStore.getOrStartPod(t.Context(), "m-nostore", &want); err != nil {
		t.Fatalf("getOrStartPod without store: %v", err)
	}
	podNoStore, err := csNoStore.CoreV1().Pods("ns").Get(t.Context(), "vxpu-executor-m-nostore", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got := podNoStore.Spec.Containers[0].Args; len(got) != 1 || got[0] != "--host=$(POD_IP)" {
		t.Errorf("pod args without store = %v, want [--host=$(POD_IP)]", got)
	}

	// Enabling a weight store replaces a running pod that started without one.
	sNoStore.UseWeightStore(weightstore.New("http://modelstore.modelstore"))
	if _, err := sNoStore.getOrStartPod(t.Context(), "m-nostore", &want); err != nil {
		t.Fatalf("getOrStartPod after enabling store: %v", err)
	}
	podReplaced, err := csNoStore.CoreV1().Pods("ns").Get(t.Context(), "vxpu-executor-m-nostore", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got := podReplaced.Spec.Containers[0].Args; len(got) != len(wantArgs) || got[0] != wantArgs[0] || got[1] != wantArgs[1] {
		t.Errorf("recreated pod args = %v, want %v", got, wantArgs)
	}
}

func TestGetOrStartPod_RecreatesMismatchedImage(t *testing.T) {
	modelKey := "test-model"
	podName := "vxpu-executor-" + modelKey
	want := PlanPlacement("nvidia-l4", 16_000_000_000)

	stale := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: podName, Namespace: "ns",
			Annotations: placementAnnotations(want, "gcr.io/gke-labs/vxpu-executor:v0.1.0", "", false),
		},
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{{Name: "executor", Image: "gcr.io/gke-labs/vxpu-executor:v0.1.0"}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.1"},
	}
	clientset := fake.NewSimpleClientset(stale)
	clientset.PrependReactor("create", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		pod := action.(k8stesting.CreateAction).GetObject().(*corev1.Pod)
		pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.2"}
		return false, nil, nil
	})
	newImage := "gcr.io/gke-labs/vxpu-executor:v0.2.0"
	s := NewServer(clientset, "ns", newImage, "nvidia-l4")
	s.agentDialer = fakeAgentDialer(t, &fakeAgent{})

	ip, err := s.getOrStartPod(t.Context(), modelKey, &want)
	if err != nil {
		t.Fatalf("getOrStartPod: %v", err)
	}
	if ip != "10.0.0.2" {
		t.Errorf("expected recreated pod IP 10.0.0.2, got %q", ip)
	}
	pod, err := clientset.CoreV1().Pods("ns").Get(t.Context(), podName, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if pod.Annotations[annotationImage] != newImage {
		t.Errorf("expected recreated pod annotation %q, got %q", newImage, pod.Annotations[annotationImage])
	}
	if len(pod.Spec.Containers) == 0 || pod.Spec.Containers[0].Image != newImage {
		t.Errorf("expected recreated pod container image %q, got %v", newImage, pod.Spec.Containers)
	}
}

func TestGetOrStartPod_FailsWithoutExecutorImage(t *testing.T) {
	s := NewServer(fake.NewSimpleClientset(), "ns", "", "nvidia-l4")
	want := PlanPlacement("nvidia-l4", 16_000_000_000)
	_, err := s.getOrStartPod(t.Context(), "model", &want)
	if err == nil || !strings.Contains(err.Error(), "no executor image configured") {
		t.Errorf("expected error about missing executor image, got %v", err)
	}
}

func TestGetOrStartPod_AcceleratorPodFitsStandardBootDisk(t *testing.T) {
	// A standard 100 GB GKE boot disk exposes roughly 43 GiB of allocatable
	// ephemeral storage. Eight single-GPU executor pods must fit within that
	// budget while still mounting a larger work volume for compile scratch.
	clientset := fake.NewSimpleClientset()
	clientset.PrependReactor("create", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		pod := action.(k8stesting.CreateAction).GetObject().(*corev1.Pod)
		pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.5"}
		return false, nil, nil
	})
	s := NewServer(clientset, "ns", "img", "nvidia-l4")
	t.Cleanup(func() { _ = s.Close() })
	want := PlanPlacement("nvidia-l4", 16_000_000_000)

	if _, err := s.getOrStartPod(t.Context(), "gemma", &want); err != nil {
		t.Fatalf("getOrStartPod: %v", err)
	}
	pod, err := clientset.CoreV1().Pods("ns").Get(t.Context(), "vxpu-executor-gemma", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("getting created pod: %v", err)
	}

	req, ok := pod.Spec.Containers[0].Resources.Requests[corev1.ResourceEphemeralStorage]
	if !ok || req.Sign() <= 0 {
		t.Fatalf("executor pod missing positive ephemeral-storage request")
	}
	const gpusPerNode = 8
	nodeAllocatable := resource.MustParse("43Gi")
	if req.Value()*gpusPerNode > nodeAllocatable.Value() {
		t.Errorf("%d executor pods request %d bytes of ephemeral storage, exceeding %s allocatable on a 100 GB boot disk",
			gpusPerNode, req.Value()*gpusPerNode, nodeAllocatable.String())
	}

	var workEmptyDir *corev1.EmptyDirVolumeSource
	for _, v := range pod.Spec.Volumes {
		if v.Name == "work" {
			workEmptyDir = v.EmptyDir
		}
	}
	if workEmptyDir == nil || workEmptyDir.SizeLimit == nil {
		t.Fatalf("executor pod missing work emptyDir sizeLimit")
	}
	if workEmptyDir.SizeLimit.Cmp(req) <= 0 {
		t.Errorf("work emptyDir sizeLimit %s must exceed ephemeral-storage request %s",
			workEmptyDir.SizeLimit.String(), req.String())
	}
}

func TestGetOrStartPod_TPUExecutorPod(t *testing.T) {
	clientset := fake.NewSimpleClientset()
	clientset.PrependReactor("create", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		pod := action.(k8stesting.CreateAction).GetObject().(*corev1.Pod)
		pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.21"}
		return false, nil, nil
	})
	s := NewServer(clientset, "ns", "img", "tpu-v6e-slice:2x2")
	t.Cleanup(func() { _ = s.Close() })

	want := PlanPlacement("tpu-v6e-slice:2x2", 64_000_000_000)
	ip, err := s.getOrStartPod(t.Context(), "gemma-tpu", &want)
	if err != nil {
		t.Fatalf("getOrStartPod(TPU): %v", err)
	}
	if ip != "10.0.0.21" {
		t.Fatalf("pod IP = %q, want 10.0.0.21", ip)
	}

	pod, err := clientset.CoreV1().Pods("ns").Get(t.Context(), "vxpu-executor-gemma-tpu", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("getting created TPU pod: %v", err)
	}
	if got := pod.Spec.NodeSelector[gkeTPUAcceleratorLabel]; got != "tpu-v6e-slice" {
		t.Errorf("nodeSelector[%s] = %q, want tpu-v6e-slice", gkeTPUAcceleratorLabel, got)
	}
	if len(pod.Spec.Tolerations) != 1 || pod.Spec.Tolerations[0].Key != string(googleTPUResource) {
		t.Errorf("TPU pod tolerations = %+v, want %s", pod.Spec.Tolerations, googleTPUResource)
	}
	c := pod.Spec.Containers[0]
	wantFour := resource.MustParse("4")
	if got := c.Resources.Requests[googleTPUResource]; got.Cmp(wantFour) != 0 {
		t.Errorf("TPU resource request = %v, want 4", got)
	}
	if got := c.Resources.Limits[googleTPUResource]; got.Cmp(wantFour) != 0 {
		t.Errorf("TPU resource limit = %v, want 4", got)
	}
	if _, hasGPU := c.Resources.Limits[nvidiaGPUResource]; hasGPU {
		t.Errorf("TPU pod must not request %s", nvidiaGPUResource)
	}
}

// TestPublicListenerServesNoExecutorMethods verifies that the router's public
// listener serves Engine and TensorWorker and rejects all Executor calls.
func TestPublicListenerServesNoExecutorMethods(t *testing.T) {
	ctx := t.Context()

	router := NewServer(fake.NewSimpleClientset(), "default", "img", "")
	rlis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	routerSrv := grpc.NewServer()
	pb.RegisterEngineServer(routerSrv, router)
	pb.RegisterTensorWorkerServer(routerSrv, router)
	go func() { _ = routerSrv.Serve(rlis) }()
	defer routerSrv.Stop()

	conn, err := grpc.NewClient(rlis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()

	client := pb.NewExecutorClient(conn)

	// Execute
	stream, err := client.Execute(ctx, &pb.ExecuteRequest{Request: &pb.GenerateRequest{SessionId: "m:s"}})
	if err == nil {
		_, err = stream.Recv()
	}
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("Execute on public listener should return Unimplemented, got %v", err)
	}

	// ExecuteChat
	_, err = client.ExecuteChat(ctx, &pb.ExecuteChatRequest{Request: &pb.ChatRequest{SessionId: "m:s"}})
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("ExecuteChat on public listener should return Unimplemented, got %v", err)
	}

	// Describe
	_, err = client.Describe(ctx, &pb.DescribeRequest{})
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("Describe on public listener should return Unimplemented, got %v", err)
	}

	// DescribeNodes
	_, err = client.DescribeNodes(ctx, &pb.DescribeNodesRequest{})
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("DescribeNodes on public listener should return Unimplemented, got %v", err)
	}

	// ServeNodes
	_, err = client.ServeNodes(ctx, &pb.ServeNodesRequest{})
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("ServeNodes on public listener should return Unimplemented, got %v", err)
	}

	// ServeRange
	_, err = client.ServeRange(ctx, &pb.ServeRangeRequest{})
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("ServeRange on public listener should return Unimplemented, got %v", err)
	}

	// GetLoad
	_, err = client.GetLoad(ctx, &pb.GetLoadRequest{})
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("GetLoad on public listener should return Unimplemented, got %v", err)
	}

	// TokenizeChat
	_, err = client.TokenizeChat(ctx, &pb.TokenizeChatRequest{})
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("TokenizeChat on public listener should return Unimplemented, got %v", err)
	}

	// GetVocab
	_, err = client.GetVocab(ctx, &pb.GetVocabRequest{})
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("GetVocab on public listener should return Unimplemented, got %v", err)
	}
}

// The rewritten manifest must reproduce config and tensors byte for
// byte (as blobserver's rewrite does): transformers validates config
// field types, and a Go number round trip would turn 30.0 into 30.
func TestRewriteViaWeightStore_PreservesConfigVerbatim(t *testing.T) {
	store := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/import") {
			w.WriteHeader(http.StatusCreated)
			return
		}
		http.NotFound(w, r)
	}))
	defer store.Close()
	s := &Server{weightStore: weightstore.New(store.URL)}
	in := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"r","revision":"main","commit_sha":"c"},` +
		`"config":{"final_logit_softcapping":30.0,"rope_theta":1000000.0,"attention_dropout":0.0,"nested":{"x":1.0}},` +
		`"files":{"abc":{"size":4,"name":"model.safetensors","source":"https://huggingface.co/r/resolve/c/model.safetensors"}},` +
		`"tensors":{"w":{"dtype":"BF16","length":4,"offset":0,"shape":[2],"file_sha256":"abc"}}}`
	out, err := s.rewriteViaWeightStore(t.Context(), in, false)
	if err != nil {
		t.Fatalf("rewriteViaWeightStore: %v", err)
	}
	var got pb.Manifest
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("rewritten manifest is not JSON: %v", err)
	}
	if want := `{"final_logit_softcapping":30.0,"rope_theta":1000000.0,"attention_dropout":0.0,"nested":{"x":1.0}}`; string(got.Config) != want {
		t.Errorf("config altered by round trip:\n got %s\nwant %s", got.Config, want)
	}
	if want := `{"w":{"dtype":"BF16","length":4,"offset":0,"shape":[2],"file_sha256":"abc"}}`; string(got.Tensors) != want {
		t.Errorf("tensors altered by round trip:\n got %s\nwant %s", got.Tensors, want)
	}
	if want := store.URL + "/blobs/abc"; got.Files["abc"].Source != want {
		t.Errorf("source: got %q want %q", got.Files["abc"].Source, want)
	}
}

type fakeAgent struct {
	pb.UnimplementedAgentServer
	mu              sync.Mutex
	endpoint        string
	softwareVersion string
	startCalls      []*pb.StartProcessRequest
	stopCalls       []*pb.StopProcessRequest
	stagePkgCalls   []*pb.StagePackagesRequest
	stagePkgErr     error
	startErrors     []error
	processStatus   *pb.ProcessStatus
}

func (f *fakeAgent) DescribeMachine(_ context.Context, _ *pb.DescribeMachineRequest) (*pb.Probe, error) {
	return &pb.Probe{SoftwareVersion: f.softwareVersion}, nil
}

func (f *fakeAgent) StartProcess(ctx context.Context, req *pb.StartProcessRequest) (*pb.StartProcessResponse, error) {
	f.startCalls = append(f.startCalls, req)
	if len(f.startErrors) > 0 {
		err := f.startErrors[0]
		f.startErrors = f.startErrors[1:]
		if err != nil {
			return nil, err
		}
	}
	endpoint := f.endpoint
	if f.processStatus != nil && f.processStatus.Endpoint != "" {
		endpoint = f.processStatus.Endpoint
	}
	if endpoint == "" {
		endpoint = "127.0.0.1:50051"
	}
	return &pb.StartProcessResponse{
		AlreadyRunning: false,
		Status: &pb.ProcessStatus{
			Id:       req.Id,
			Process:  req.Process,
			State:    "running",
			Pid:      1234,
			Endpoint: endpoint,
		},
	}, nil
}

func (f *fakeAgent) StopProcess(ctx context.Context, req *pb.StopProcessRequest) (*pb.StopProcessResponse, error) {
	f.stopCalls = append(f.stopCalls, req)
	return &pb.StopProcessResponse{}, nil
}

func (f *fakeAgent) StagePackages(ctx context.Context, req *pb.StagePackagesRequest) (*pb.StagePackagesResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.stagePkgCalls = append(f.stagePkgCalls, req)
	if f.stagePkgErr != nil {
		return nil, f.stagePkgErr
	}
	return &pb.StagePackagesResponse{}, nil
}

func (f *fakeAgent) GetProcess(ctx context.Context, req *pb.GetProcessRequest) (*pb.GetProcessResponse, error) {
	if f.processStatus != nil {
		return &pb.GetProcessResponse{Status: f.processStatus}, nil
	}
	endpoint := f.endpoint
	if endpoint == "" {
		endpoint = "127.0.0.1:50051"
	}
	return &pb.GetProcessResponse{
		Status: &pb.ProcessStatus{
			Id:       req.Id,
			Process:  "executor",
			State:    "running",
			Pid:      1234,
			Endpoint: endpoint,
		},
	}, nil
}

func fakeAgentDialer(t *testing.T, agentSrv pb.AgentServer) func(string) (*grpc.ClientConn, error) {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	s := grpc.NewServer()
	pb.RegisterAgentServer(s, agentSrv)
	go s.Serve(lis)
	t.Cleanup(func() {
		s.Stop()
		lis.Close()
	})
	return func(addr string) (*grpc.ClientConn, error) {
		return grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	}
}

func TestAgentConnectionReused(t *testing.T) {
	ctx := t.Context()
	agent := &fakeAgent{endpoint: "10.0.0.1:50051"}
	router := NewServer(fake.NewSimpleClientset(), "default", "img", "")

	dialCount := 0
	underlyingDialer := fakeAgentDialer(t, agent)
	router.agentDialer = func(addr string) (*grpc.ClientConn, error) {
		dialCount++
		return underlyingDialer(addr)
	}

	// First call to startRuntime dials the agent.
	if _, err := router.startRuntime(ctx, "10.0.0.1"); err != nil {
		t.Fatalf("startRuntime: %v", err)
	}
	if dialCount != 1 {
		t.Errorf("dialCount after first call = %d, want 1", dialCount)
	}

	// Second call for the same host reuses the pooled connection.
	if _, err := router.startRuntime(ctx, "10.0.0.1"); err != nil {
		t.Fatalf("startRuntime: %v", err)
	}
	if dialCount != 1 {
		t.Errorf("dialCount after second call = %d, want 1", dialCount)
	}
}

func TestStartRuntime_ReturnsErrorAfterOneCall(t *testing.T) {
	ctx := t.Context()
	agent := &fakeAgent{
		startErrors: []error{
			status.Error(codes.InvalidArgument, "unknown process \"executor\""),
		},
	}
	router := NewServer(fake.NewSimpleClientset(), "default", "img", "")
	router.agentDialer = fakeAgentDialer(t, agent)

	_, err := router.startRuntime(ctx, "10.0.0.3")
	if err == nil {
		t.Fatal("expected startRuntime to fail, got nil")
	}
	if status.Code(err) != codes.InvalidArgument {
		t.Errorf("got error code %v, want InvalidArgument", status.Code(err))
	}
	if len(agent.startCalls) != 1 {
		t.Errorf("got %d start calls, want exactly 1", len(agent.startCalls))
	}
}
