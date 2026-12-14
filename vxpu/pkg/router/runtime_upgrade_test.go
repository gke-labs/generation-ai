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
	"encoding/json"
	stderrors "errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8sruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	clienttesting "k8s.io/client-go/testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

// multiModelArtifactStore is an in-memory modelstore fake serving multiple
// models and runtime-keyed compiled artifacts.
type multiModelArtifactStore struct {
	mu        sync.Mutex
	commits   map[string]string
	artifacts map[string]map[string][]byte
}

func newMultiModelArtifactStore() *multiModelArtifactStore {
	return &multiModelArtifactStore{
		commits:   map[string]string{},
		artifacts: map[string]map[string][]byte{},
	}
}

func (m *multiModelArtifactStore) addModel(repo, commit string) {
	m.mu.Lock()
	m.commits[strings.ToLower(repo)] = commit
	m.mu.Unlock()
}

func (m *multiModelArtifactStore) addArtifact(t *testing.T, repo, commit, runtimeImg, manifestJSON string, prefillBytes []byte) {
	t.Helper()
	artRepo := weightstore.ArtifactRepository(repo)
	tag := artifactTag(commit, runtimeImg)
	decodeGraph := makePT2DecodeGraph(t, `[
		{"name": "linear_q", "target": "torch.ops.aten.linear.default", "outputs": [{"as_tensor": {"name": "linear_q"}}]}
	]`, "linear_q")
	m.mu.Lock()
	m.artifacts[artRepo+":"+tag] = map[string][]byte{
		"manifest.json": []byte(manifestJSON),
		"binding.json":  []byte(`{}`),
		"prefill.pt2":   prefillBytes,
		"decode.pt2":    decodeGraph,
	}
	m.mu.Unlock()
}

func (m *multiModelArtifactStore) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/import") {
		w.WriteHeader(http.StatusCreated)
		return
	}
	if strings.HasPrefix(r.URL.Path, "/v2/") {
		repo, tag, ok := strings.Cut(strings.TrimPrefix(r.URL.Path, "/v2/"), "/manifests/")
		if !ok {
			http.NotFound(w, r)
			return
		}
		if strings.HasPrefix(repo, "vxpu-artifacts/") {
			if _, exists := m.artifacts[repo+":"+tag]; !exists {
				http.NotFound(w, r)
				return
			}
			w.WriteHeader(http.StatusOK)
			return
		}
		if commit, ok := m.commits[strings.ToLower(repo)]; ok {
			_ = json.NewEncoder(w).Encode(weightstore.Manifest{
				SchemaVersion: 2,
				Annotations: map[string]string{
					weightstore.AnnotationHubRepo:     repo,
					weightstore.AnnotationHubRevision: tag,
					weightstore.AnnotationHubCommit:   commit,
				},
			})
			return
		}
		http.NotFound(w, r)
		return
	}
	if repo, rest, ok := strings.Cut(strings.TrimPrefix(r.URL.Path, "/"), "/resolve/"); ok {
		if tag, file, ok := strings.Cut(rest, "/"); ok {
			if data, ok := m.artifacts[repo+":"+tag][file]; ok {
				_, _ = w.Write(data)
				return
			}
		}
	}
	http.NotFound(w, r)
}

type runtimeUpgradeFixture struct {
	store     *multiModelArtifactStore
	storeURL  string
	exec      *reconcilerFakeExecutor
	clientset *fake.Clientset
	server    *Server
	creates   atomic.Int32
	deletes   atomic.Int32
}

func newRuntimeUpgradeFixture(t *testing.T, targetRuntime, fallbackRuntime string, preExisting ...k8sruntime.Object) *runtimeUpgradeFixture {
	t.Helper()
	store := newMultiModelArtifactStore()
	ms := httptest.NewServer(store)
	t.Cleanup(ms.Close)

	exec := &reconcilerFakeExecutor{}
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen: %v", err)
	}
	gs := grpc.NewServer()
	pb.RegisterExecutorServer(gs, exec)
	go func() { _ = gs.Serve(lis) }()
	t.Cleanup(gs.Stop)

	f := &runtimeUpgradeFixture{
		store:     store,
		storeURL:  ms.URL,
		exec:      exec,
		clientset: fake.NewSimpleClientset(preExisting...),
	}
	f.clientset.PrependReactor("create", "pods", func(action clienttesting.Action) (bool, k8sruntime.Object, error) {
		f.creates.Add(1)
		pod := action.(clienttesting.CreateAction).GetObject().(*corev1.Pod)
		pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "127.0.0.1"}
		return false, nil, nil
	})
	f.clientset.PrependReactor("delete", "pods", func(action clienttesting.Action) (bool, k8sruntime.Object, error) {
		f.deletes.Add(1)
		return false, nil, nil
	})

	s := NewServer(f.clientset, "default", targetRuntime, "")
	t.Cleanup(func() { _ = s.Close() })
	if fallbackRuntime != "" {
		s.UseFallbackRuntimeImage(fallbackRuntime)
	}
	s.agentDialer = fakeAgentDialer(t, &reconcilerFakeAgent{endpoint: lis.Addr().String()})
	s.UseWeightStore(weightstore.New(ms.URL))
	s.Reconciler().Stop()
	s.reconciler = NewModelReconciler(s,
		WithPollInterval(15*time.Millisecond),
		WithResyncPeriod(40*time.Millisecond),
		WithKeepAlive(0),
	)
	s.reconciler.Start(t.Context())
	f.server = s
	return f
}

func testModelManifest(repo, commit string) string {
	return fmt.Sprintf(
		`{"format":"vxpu-manifest/v1alpha1","source":{"repo":%q,"revision":"main","commit_sha":%q},"config":{},"files":{"w":{"size":42,"name":"model.safetensors","source":"https://huggingface.co/%s/resolve/c/model.safetensors"}},"tensors":{}}`,
		repo, commit, repo,
	)
}

func TestRuntimeUpgrade_FallbackServingAndPerModelCutover(t *testing.T) {
	const (
		runtimeV1 = "gcr.io/test/vxpu-runtime:v1"
		runtimeV2 = "gcr.io/test/vxpu-runtime:v2"
		commitA   = "aaaaaaaaaaaaaaaaaaaa"
		commitB   = "bbbbbbbbbbbbbbbbbbbb"
		commitI   = "cccccccccccccccccccc"
		commitW   = "dddddddddddddddddddd"
	)

	f := newRuntimeUpgradeFixture(t, runtimeV1, "")
	manifestA := testModelManifest("org/alpha", commitA)
	manifestB := testModelManifest("org/beta", commitB)
	manifestIdle := testModelManifest("org/idle", commitI)
	f.store.addModel("org/alpha", commitA)
	f.store.addModel("org/beta", commitB)
	f.store.addModel("org/idle", commitI)
	f.store.addModel("org/weights-only", commitW)
	f.store.addArtifact(t, "org/alpha", commitA, runtimeV1, manifestA, []byte("alpha-v1"))
	f.store.addArtifact(t, "org/beta", commitB, runtimeV1, manifestB, []byte("beta-v1"))
	f.store.addArtifact(t, "org/idle", commitI, runtimeV1, manifestIdle, []byte("idle-v1"))

	ctx := t.Context()
	if _, err := f.server.NewSession(ctx, &pb.NewSessionRequest{Model: "org/alpha"}); err != nil {
		t.Fatalf("NewSession(alpha on v1): %v", err)
	}
	if _, err := f.server.NewSession(ctx, &pb.NewSessionRequest{Model: "org/beta"}); err != nil {
		t.Fatalf("NewSession(beta on v1): %v", err)
	}
	keyA, keyB := artifactKey(manifestA), artifactKey(manifestB)
	podA, podB := "vxpu-executor-"+keyA, "vxpu-executor-"+keyB

	// Different revision spelling resolving to the same commit must not bump generation or reload.
	genBefore := f.server.ModelStatus(keyA).ObservedGeneration
	if _, err := f.server.NewSession(ctx, &pb.NewSessionRequest{Model: "org/alpha", Revision: commitA}); err != nil {
		t.Fatalf("NewSession(alpha by commit): %v", err)
	}
	if got := f.server.ModelStatus(keyA).ObservedGeneration; got != genBefore {
		t.Fatalf("revision alias bumped generation from %d to %d", genBefore, got)
	}

	// Roll out runtimeV2 without setting fallback; already-loaded models must keep serving on v1.
	f.server.SetRuntimeImage(runtimeV2, "")

	jobA := compileJobName(weightstore.ArtifactRepository("org/alpha"), artifactTag(commitA, runtimeV2))
	jobB := compileJobName(weightstore.ArtifactRepository("org/beta"), artifactTag(commitB, runtimeV2))
	jobIdle := compileJobName(weightstore.ArtifactRepository("org/idle"), artifactTag(commitI, runtimeV2))

	waitForCondition(t, 3*time.Second, "background compile jobs for active models", func() bool {
		_, errA := f.clientset.BatchV1().Jobs("default").Get(ctx, jobA, metav1.GetOptions{})
		_, errB := f.clientset.BatchV1().Jobs("default").Get(ctx, jobB, metav1.GetOptions{})
		return errA == nil && errB == nil
	})
	if _, err := f.clientset.BatchV1().Jobs("default").Get(ctx, jobIdle, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Fatalf("idle model should not be pre-emptively compiled, got err=%v", err)
	}
	if f.deletes.Load() != 0 {
		t.Fatalf("pods deleted while compiling v2 = %d, want 0", f.deletes.Load())
	}
	if _, err := f.server.NewSession(ctx, &pb.NewSessionRequest{Model: "org/alpha"}); err != nil {
		t.Fatalf("NewSession(alpha during v2 compile): %v", err)
	}
	if st := f.server.ModelStatus(keyA); st.Phase != InstancePhasePassed || st.RuntimeImage != runtimeV1 || st.TargetRuntimeImage != runtimeV2 {
		t.Fatalf("alpha status during compile = %+v, want Passed on v1 targeting v2", st)
	}

	// Deterministically verify cutover waits while an inference turn is in flight.
	endTurn, ok := f.server.reconciler.BeginRequest(keyA)
	if !ok {
		t.Fatalf("BeginRequest(alpha) blocked unexpectedly before cutover")
	}
	f.store.addArtifact(t, "org/alpha", commitA, runtimeV2, manifestA, []byte("alpha-v2"))
	if err := f.server.reconciler.Reconcile(ctx, keyA); !stderrors.Is(err, errRuntimeUpgrading) {
		t.Fatalf("Reconcile(alpha) with active turn = %v, want errRuntimeUpgrading", err)
	}
	pA, _ := f.clientset.CoreV1().Pods("default").Get(ctx, podA, metav1.GetOptions{})
	if got := pA.Annotations[annotationImage]; got != runtimeV1 {
		t.Fatalf("alpha cut over while turn was in flight: pod image = %q, want %q", got, runtimeV1)
	}

	// Release the in-flight turn; alpha cuts over to runtimeV2 while beta stays on runtimeV1.
	endTurn()
	waitForCondition(t, 3*time.Second, "alpha cutover to runtimeV2", func() bool {
		st := f.server.ModelStatus(keyA)
		return st.Phase == InstancePhasePassed && st.RuntimeImage == runtimeV2 && st.TargetRuntimeImage == ""
	})
	pA, _ = f.clientset.CoreV1().Pods("default").Get(ctx, podA, metav1.GetOptions{})
	if pA.Spec.Containers[0].Image != runtimeV2 || pA.Annotations[annotationImage] != runtimeV2 {
		t.Fatalf("alpha pod after cutover = (image=%q, ann=%q), want %q", pA.Spec.Containers[0].Image, pA.Annotations[annotationImage], runtimeV2)
	}
	if got := f.exec.lastLoadedPrefill(); got != "alpha-v2" {
		t.Fatalf("executor prefill after alpha cutover = %q, want %q", got, "alpha-v2")
	}
	pB, _ := f.clientset.CoreV1().Pods("default").Get(ctx, podB, metav1.GetOptions{})
	if pB.Spec.Containers[0].Image != runtimeV1 {
		t.Fatalf("beta pod image before beta artifact ready = %q, want %q", pB.Spec.Containers[0].Image, runtimeV1)
	}
	if _, err := f.server.NewSession(ctx, &pb.NewSessionRequest{Model: "org/beta"}); err != nil {
		t.Fatalf("NewSession(beta still on v1): %v", err)
	}

	// Publish beta's v2 artifact; beta cuts over independently.
	f.store.addArtifact(t, "org/beta", commitB, runtimeV2, manifestB, []byte("beta-v2"))
	waitForCondition(t, 3*time.Second, "beta cutover to runtimeV2", func() bool {
		st := f.server.ModelStatus(keyB)
		return st.Phase == InstancePhasePassed && st.RuntimeImage == runtimeV2 && st.TargetRuntimeImage == ""
	})
	pB, _ = f.clientset.CoreV1().Pods("default").Get(ctx, podB, metav1.GetOptions{})
	if pB.Spec.Containers[0].Image != runtimeV2 {
		t.Fatalf("beta pod image after cutover = %q, want %q", pB.Spec.Containers[0].Image, runtimeV2)
	}

	// Idle model with v1 artifact stays untouched; weights-only idle model uses lazy auto-compile.
	if _, err := f.clientset.BatchV1().Jobs("default").Get(ctx, jobIdle, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Fatalf("idle model unexpectedly compiled, err=%v", err)
	}
	_, err := f.server.NewSession(ctx, &pb.NewSessionRequest{Model: "org/weights-only"})
	if status.Code(err) != codes.FailedPrecondition || !strings.Contains(err.Error(), "compiling artifact") {
		t.Fatalf("NewSession(weights-only) = %v, want FailedPrecondition compiling artifact", err)
	}
	jobW := compileJobName(weightstore.ArtifactRepository("org/weights-only"), artifactTag(commitW, runtimeV2))
	if _, err := f.clientset.BatchV1().Jobs("default").Get(ctx, jobW, metav1.GetOptions{}); err != nil {
		t.Fatalf("expected lazy auto-compile job %s: %v", jobW, err)
	}
}

func TestRuntimeUpgrade_RestartAdoptsFallbackPodAndSurvivesCompileFailure(t *testing.T) {
	const (
		runtimeV1 = "gcr.io/test/vxpu-runtime:v1"
		runtimeV2 = "gcr.io/test/vxpu-runtime:v2"
		commitA   = "eeeeeeeeeeeeeeeeeeee"
	)

	f := newRuntimeUpgradeFixture(t, runtimeV2, runtimeV1)
	manifestA := testModelManifest("org/alpha", commitA)
	f.store.addModel("org/alpha", commitA)
	f.store.addArtifact(t, "org/alpha", commitA, runtimeV1, manifestA, []byte("alpha-v1"))

	keyA := artifactKey(manifestA)
	ctx := t.Context()
	// Seed a running v1 pod matching the pre-restart router's placement and store URL.
	preExistingPod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:        "vxpu-executor-" + keyA,
			Namespace:   "default",
			Annotations: placementAnnotations(PlanPlacement("", 42), runtimeV1, f.storeURL, false),
		},
		Spec:   corev1.PodSpec{Containers: []corev1.Container{{Name: "executor", Image: runtimeV1}}},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "127.0.0.1"},
	}
	if _, err := f.clientset.CoreV1().Pods("default").Create(ctx, preExistingPod, metav1.CreateOptions{}); err != nil {
		t.Fatalf("seed v1 pod: %v", err)
	}
	f.creates.Store(0)

	// First request after restart adopts the running v1 pod without recreating it.
	if _, err := f.server.NewSession(ctx, &pb.NewSessionRequest{Model: "org/alpha"}); err != nil {
		t.Fatalf("NewSession after restart: %v", err)
	}
	if f.creates.Load() != 0 || f.deletes.Load() != 0 {
		t.Fatalf("router recreated adopted v1 pod: creates=%d deletes=%d, want 0/0", f.creates.Load(), f.deletes.Load())
	}

	jobA := compileJobName(weightstore.ArtifactRepository("org/alpha"), artifactTag(commitA, runtimeV2))
	waitForCondition(t, 3*time.Second, "v2 compile job creation after adoption", func() bool {
		_, err := f.clientset.BatchV1().Jobs("default").Get(ctx, jobA, metav1.GetOptions{})
		return err == nil
	})

	// Failing the background compile Job records RuntimeUpgradeError without poisoning LastError or serving.
	j, err := f.clientset.BatchV1().Jobs("default").Get(ctx, jobA, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get compile job: %v", err)
	}
	j.Status.Conditions = []batchv1.JobCondition{{
		Type:               batchv1.JobFailed,
		Status:             corev1.ConditionTrue,
		Reason:             "BackoffLimitExceeded",
		LastTransitionTime: metav1.Now(),
	}}
	if _, err := f.clientset.BatchV1().Jobs("default").UpdateStatus(ctx, j, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("update compile job status: %v", err)
	}
	waitForCondition(t, 3*time.Second, "compile failure recorded in RuntimeUpgradeError", func() bool {
		st := f.server.ModelStatus(keyA)
		return st.Phase == InstancePhasePassed && st.RuntimeImage == runtimeV1 && st.RuntimeUpgradeError != nil && st.LastError == nil
	})
	if _, err := f.server.NewSession(ctx, &pb.NewSessionRequest{Model: "org/alpha"}); err != nil {
		t.Fatalf("NewSession while v2 compile failed: %v", err)
	}
	if f.creates.Load() != 0 || f.deletes.Load() != 0 {
		t.Fatalf("pod churn on compile failure: creates=%d deletes=%d, want 0/0", f.creates.Load(), f.deletes.Load())
	}

	// Once the v2 artifact appears in modelstore, resync cuts the model over to runtimeV2.
	f.store.addArtifact(t, "org/alpha", commitA, runtimeV2, manifestA, []byte("alpha-v2"))
	waitForCondition(t, 3*time.Second, "cutover to runtimeV2 after artifact appears", func() bool {
		st := f.server.ModelStatus(keyA)
		return st.Phase == InstancePhasePassed && st.RuntimeImage == runtimeV2 && st.TargetRuntimeImage == "" && st.RuntimeUpgradeError == nil
	})
	if f.creates.Load() != 1 || f.deletes.Load() != 1 {
		t.Fatalf("pod replacement counts on cutover: creates=%d deletes=%d, want 1/1", f.creates.Load(), f.deletes.Load())
	}
	if got := f.exec.lastLoadedPrefill(); got != "alpha-v2" {
		t.Fatalf("executor prefill after cutover = %q, want %q", got, "alpha-v2")
	}
}
