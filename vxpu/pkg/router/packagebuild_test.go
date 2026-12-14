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
	"fmt"
	"io"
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
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/health"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
	"k8s.io/client-go/util/workqueue"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

// pkgTestStore is a minimal in-process OCI modelstore supporting packages,
// compile requests, compile failures, and uploaded artifacts.
type pkgTestStore struct {
	mu        sync.Mutex
	blobs     map[string][]byte
	manifests map[string][]byte
	srv       *httptest.Server
}

func newPkgTestStore(t *testing.T) (*pkgTestStore, *weightstore.Client) {
	t.Helper()
	st := &pkgTestStore{
		blobs:     make(map[string][]byte),
		manifests: make(map[string][]byte),
	}
	st.srv = httptest.NewServer(http.HandlerFunc(st.serveHTTP))
	t.Cleanup(st.srv.Close)
	return st, weightstore.New(st.srv.URL)
}

func (s *pkgTestStore) serveHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/import") {
		w.WriteHeader(http.StatusCreated)
		return
	}
	if !strings.HasPrefix(r.URL.Path, "/v2/") {
		http.NotFound(w, r)
		return
	}
	path := strings.TrimPrefix(r.URL.Path, "/v2/")
	s.mu.Lock()
	defer s.mu.Unlock()

	switch {
	case r.Method == http.MethodPost && strings.HasSuffix(path, "/blobs/uploads/"):
		body, _ := io.ReadAll(r.Body)
		digest := r.URL.Query().Get("digest")
		if digest == "" {
			sum := sha256.Sum256(body)
			digest = "sha256:" + hex.EncodeToString(sum[:])
		}
		s.blobs[digest] = body
		w.WriteHeader(http.StatusCreated)
	case r.Method == http.MethodGet && strings.Contains(path, "/blobs/"):
		digest := path[strings.LastIndex(path, "/")+1:]
		body, ok := s.blobs[digest]
		if !ok {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write(body)
	case strings.Contains(path, "/manifests/"):
		i := strings.Index(path, "/manifests/")
		key := path[:i] + ":" + path[i+len("/manifests/"):]
		switch r.Method {
		case http.MethodPut:
			body, _ := io.ReadAll(r.Body)
			s.manifests[key] = body
			w.WriteHeader(http.StatusCreated)
		case http.MethodHead:
			if _, ok := s.manifests[key]; ok {
				w.WriteHeader(http.StatusOK)
			} else {
				http.NotFound(w, r)
			}
		case http.MethodGet:
			if m, ok := s.manifests[key]; ok {
				_, _ = w.Write(m)
			} else {
				http.NotFound(w, r)
			}
		default:
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		}
	default:
		http.NotFound(w, r)
	}
}

func (s *pkgTestStore) putPackage(model, key string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	repo := weightstore.PackageRepository(model)
	data := []byte("pt2-" + key)
	sum := sha256.Sum256(data)
	digest := "sha256:" + hex.EncodeToString(sum[:])
	s.blobs[digest] = data
	m, _ := json.Marshal(weightstore.Manifest{
		SchemaVersion: 2,
		MediaType:     "application/vnd.oci.image.manifest.v1+json",
		Config:        weightstore.EmptyConfig,
		Layers: []weightstore.Layer{{
			MediaType:   weightstore.MediaTypeFile,
			Digest:      digest,
			Size:        int64(len(data)),
			Annotations: map[string]string{"org.opencontainers.image.title": key + ".pt2"},
		}},
	})
	s.manifests[repo+":"+key] = m
}

func (s *pkgTestStore) hasPackage(model, key string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.manifests[weightstore.PackageRepository(model)+":"+key]
	return ok
}

func (s *pkgTestStore) artifactTags(model string) []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	prefix := weightstore.ArtifactRepository(model) + ":"
	var tags []string
	for k := range s.manifests {
		if strings.HasPrefix(k, prefix) {
			tags = append(tags, strings.TrimPrefix(k, prefix))
		}
	}
	return tags
}

// storeBackedAgent stages packages only when they exist in store.
type storeBackedAgent struct {
	pb.UnimplementedAgentServer
	mu              sync.Mutex
	store           *pkgTestStore
	endpoint        string
	softwareVersion string
	compilerAddr    string
	onStageMissing  func(model string, keys []string)
}

func (a *storeBackedAgent) DescribeMachine(context.Context, *pb.DescribeMachineRequest) (*pb.Probe, error) {
	return &pb.Probe{SoftwareVersion: a.softwareVersion}, nil
}

func (a *storeBackedAgent) GetProcess(_ context.Context, req *pb.GetProcessRequest) (*pb.GetProcessResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	id := req.GetId()
	if id == "executor" {
		return &pb.GetProcessResponse{Status: &pb.ProcessStatus{Id: id, State: "running", Endpoint: a.endpoint}}, nil
	}
	if strings.HasPrefix(id, "compiler") && a.compilerAddr != "" {
		return &pb.GetProcessResponse{Status: &pb.ProcessStatus{Id: id, State: "running", Endpoint: a.compilerAddr}}, nil
	}
	return nil, status.Error(codes.NotFound, "not found")
}

func (a *storeBackedAgent) StartProcess(_ context.Context, req *pb.StartProcessRequest) (*pb.StartProcessResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if req.GetProcess() == "compiler" && a.compilerAddr != "" {
		return &pb.StartProcessResponse{Status: &pb.ProcessStatus{Id: req.GetId(), State: "running", Endpoint: a.compilerAddr}}, nil
	}
	return &pb.StartProcessResponse{Status: &pb.ProcessStatus{Id: req.GetId(), State: "running", Endpoint: a.endpoint}}, nil
}

func (a *storeBackedAgent) StopProcess(context.Context, *pb.StopProcessRequest) (*pb.StopProcessResponse, error) {
	return &pb.StopProcessResponse{}, nil
}

func (a *storeBackedAgent) StagePackages(_ context.Context, req *pb.StagePackagesRequest) (*pb.StagePackagesResponse, error) {
	var missing []string
	for _, k := range req.GetKeys() {
		if !a.store.hasPackage(req.GetModel(), k) {
			missing = append(missing, k)
		}
	}
	if len(missing) > 0 {
		a.mu.Lock()
		hook := a.onStageMissing
		a.mu.Unlock()
		if hook != nil {
			hook(req.GetModel(), missing)
		}
		return nil, status.Errorf(codes.FailedPrecondition, "missing package(s) [%s]", strings.Join(missing, ", "))
	}
	return &pb.StagePackagesResponse{}, nil
}

// pkgJobFixture wires a router Server + ModelReconciler against a fake K8s
// clientset, fake executor, store-backed agent, and in-process modelstore.
type pkgJobFixture struct {
	server    *Server
	clientset *fake.Clientset
	store     *pkgTestStore
	wsClient  *weightstore.Client
	exec      *loadingExecutor
	agent     *storeBackedAgent
	namespace string
}

func newPkgJobFixture(t *testing.T, clientset *fake.Clientset, st *pkgTestStore, ws *weightstore.Client, accelerator, machineKind string) *pkgJobFixture {
	t.Helper()
	if clientset == nil {
		clientset = fake.NewClientset()
	}
	if st == nil || ws == nil {
		st, ws = newPkgTestStore(t)
	}

	execLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen executor: %v", err)
	}
	exec := &loadingExecutor{
		acceptAnyGraph: true,
		probe:          probeJSONForMachine(t, machineKind),
	}
	execSrv := grpc.NewServer()
	pb.RegisterExecutorServer(execSrv, exec)
	go func() { _ = execSrv.Serve(execLis) }()
	t.Cleanup(func() {
		execSrv.Stop()
		_ = execLis.Close()
	})

	agentLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen agent: %v", err)
	}
	agent := &storeBackedAgent{
		store:           st,
		endpoint:        execLis.Addr().String(),
		softwareVersion: "deadbeef",
	}
	agentSrv := grpc.NewServer()
	pb.RegisterAgentServer(agentSrv, agent)
	go func() { _ = agentSrv.Serve(agentLis) }()
	t.Cleanup(func() {
		agentSrv.Stop()
		_ = agentLis.Close()
	})

	const ns = "ns"
	s := NewServer(clientset, ns, "registry/vxpu-executor:v42", accelerator)
	s.Reconciler().Stop()
	s.UseWeightStore(ws)
	s.agentDialer = func(string) (*grpc.ClientConn, error) {
		return grpc.NewClient(agentLis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	}
	limiter := workqueue.NewTypedItemExponentialFailureRateLimiter[string](15*time.Millisecond, 50*time.Millisecond)
	s.reconciler = NewModelReconciler(s,
		WithPollInterval(15*time.Millisecond),
		WithResyncPeriod(time.Hour),
		WithRateLimiter(limiter),
	)
	s.reconciler.Start(t.Context())
	t.Cleanup(func() { _ = s.Close() })

	return &pkgJobFixture{
		server:    s,
		clientset: clientset,
		store:     st,
		wsClient:  ws,
		exec:      exec,
		agent:     agent,
		namespace: ns,
	}
}

func seedRunningExecutorPod(t *testing.T, cs kubernetes.Interface, ns, key, accelerator, imageName, storeURL string, manifest string) {
	t.Helper()
	bytes, _ := weightBytes(manifest)
	p := PlanPlacement(accelerator, bytes)
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:        "vxpu-executor-" + key,
			Namespace:   ns,
			Annotations: placementAnnotations(p, imageName, storeURL, false),
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.2"},
	}
	if _, err := cs.CoreV1().Pods(ns).Create(t.Context(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatalf("create executor pod: %v", err)
	}
}

func testPackagedPlan(keys ...string) *planpb.PlanFile {
	segs := make([]*planpb.Segment, 0, len(keys))
	for i, k := range keys {
		segs = append(segs, &planpb.Segment{
			Name:       fmt.Sprintf("submod_%d", i),
			Run:        planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
			PackageKey: k,
		})
	}
	return &planpb.PlanFile{
		TreeCommit: "deadbeef",
		Programs: []*planpb.Program{{
			Name:     kernelplan.ProgramNameDecode,
			Segments: segs,
		}},
	}
}

func waitForJob(t *testing.T, ctx context.Context, cs kubernetes.Interface, ns string) *batchv1.Job {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		list, err := cs.BatchV1().Jobs(ns).List(ctx, metav1.ListOptions{})
		if err == nil && len(list.Items) > 0 {
			return &list.Items[0]
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatal("timed out waiting for package compile Job to be created")
	return nil
}

func pkgTestManifest(repo, id string) string {
	return fmt.Sprintf(
		`{"format":"vxpu-manifest/v1alpha1","source":{"repo":%q},"id":%q,"files":{"w":{"size":42,"name":"model.safetensors","source":"file:///tmp/model.safetensors"}},"tensors":{}}`,
		repo, id,
	)
}

func TestPackageBuildJob_SpecAndLifecycle(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newPkgJobFixture(t, nil, nil, nil, "nvidia-l4", "g2-standard-48")
	manifest := pkgTestManifest("org/m", "1")
	key := artifactKey(manifest)
	seedRunningExecutorPod(t, f.clientset, f.namespace, key, "nvidia-l4", f.server.imageName, f.wsClient.URL(), manifest)

	k1 := strings.Repeat("a", 32)
	k2 := strings.Repeat("b", 32)
	plan := testPackagedPlan(k1, k2)

	gen := f.server.reconciler.SetDesired(InstanceDesired{
		Key:      key,
		Model:    "org/m",
		Artifact: "vxpu-artifacts/org/m:v1",
		Request:  &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: plan, AllowFallback: proto.Bool(false)},
	})

	job := waitForJob(t, ctx, f.clientset, f.namespace)

	// Verify deterministic RFC 1123 name, labels, annotations, and GPU pod spec.
	if errs := validation.IsDNS1123Label(job.Name); len(errs) > 0 {
		t.Errorf("job name %q is not a valid RFC 1123 label: %v", job.Name, errs)
	}
	if job.Labels["app"] != labelPackageCompileApp || job.Labels[labelPackageBuild] != job.Name {
		t.Errorf("job labels = %v, want app=%s and %s=%s", job.Labels, labelPackageCompileApp, labelPackageBuild, job.Name)
	}
	if job.Annotations["vxpu.gke-labs.dev/model"] != "org/m" ||
		job.Annotations["vxpu.gke-labs.dev/artifact"] != "vxpu-artifacts/org/m:v1" ||
		job.Annotations[annotationSoftwareVer] != "deadbeef" ||
		job.Annotations[annotationPackageKeys] != k1+","+k2 {
		t.Errorf("unexpected job annotations: %v", job.Annotations)
	}
	podSpec := job.Spec.Template.Spec
	if podSpec.ServiceAccountName != agentServiceAccountName {
		t.Errorf("ServiceAccountName = %q, want %q", podSpec.ServiceAccountName, agentServiceAccountName)
	}
	if podSpec.AutomountServiceAccountToken == nil || *podSpec.AutomountServiceAccountToken {
		t.Errorf("AutomountServiceAccountToken = %v, want false", podSpec.AutomountServiceAccountToken)
	}
	if got := podSpec.NodeSelector["cloud.google.com/gke-accelerator"]; got != "nvidia-l4" {
		t.Errorf("nodeSelector accelerator = %q, want nvidia-l4", got)
	}
	if len(podSpec.Tolerations) != 1 || podSpec.Tolerations[0].Key != "nvidia.com/gpu" || podSpec.Tolerations[0].Effect != corev1.TaintEffectNoSchedule {
		t.Errorf("tolerations = %+v, want nvidia.com/gpu NoSchedule toleration", podSpec.Tolerations)
	}
	c := podSpec.Containers[0]
	if got := c.Resources.Limits[corev1.ResourceName("nvidia.com/gpu")]; got.Cmp(resource.MustParse("1")) != 0 {
		t.Errorf("gpu limit = %v, want 1", got)
	}
	if got := c.Resources.Requests[corev1.ResourceEphemeralStorage]; got.Cmp(resource.MustParse("4Gi")) != 0 {
		t.Errorf("ephemeral-storage request = %v, want 4Gi", got)
	}
	var hasLDPath, hasLibPath bool
	for _, e := range c.Env {
		if e.Name == "LD_LIBRARY_PATH" && e.Value == "/usr/local/nvidia/lib64" {
			hasLDPath = true
		}
		if e.Name == "LIBRARY_PATH" && e.Value == "/usr/local/nvidia/lib64" {
			hasLibPath = true
		}
	}
	if !hasLDPath {
		t.Errorf("container env %+v missing LD_LIBRARY_PATH=/usr/local/nvidia/lib64", c.Env)
	}
	if !hasLibPath {
		t.Errorf("container env %+v missing LIBRARY_PATH=/usr/local/nvidia/lib64", c.Env)
	}
	var reqRef string
	for _, arg := range c.Args {
		if strings.HasPrefix(arg, "--compile-request=") {
			reqRef = strings.TrimPrefix(arg, "--compile-request=")
		}
	}
	storedReq, err := f.wsClient.GetCompileRequest(ctx, reqRef)
	if err != nil {
		t.Fatalf("GetCompileRequest(%q): %v", reqRef, err)
	}
	if storedReq.GetModel() != "org/m" || storedReq.GetDevice() != "cuda" || len(storedReq.GetPackages()) != 2 {
		t.Errorf("stored CompileRequest = (model=%q, device=%q, pkgs=%d), want (org/m, cuda, 2)",
			storedReq.GetModel(), storedReq.GetDevice(), len(storedReq.GetPackages()))
	}

	// While active, status stays Loading; mid-build upload of k1 alone must not spawn a second Job.
	if st := f.server.reconciler.Status(key); st.Phase != InstancePhaseLoading {
		t.Fatalf("phase while active = %v, want %v", st.Phase, InstancePhaseLoading)
	}
	f.store.putPackage("org/m", k1)
	time.Sleep(60 * time.Millisecond)
	jobsList, err := f.clientset.BatchV1().Jobs(f.namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("List jobs: %v", err)
	}
	if len(jobsList.Items) != 1 {
		t.Fatalf("jobs after partial upload = %d, want 1", len(jobsList.Items))
	}

	// Upload remaining package and mark Job Succeeded: instance transitions to Passed.
	f.store.putPackage("org/m", k2)
	job.Status.Succeeded = 1
	if _, err := f.clientset.BatchV1().Jobs(f.namespace).UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}
	st, err := f.server.reconciler.Wait(ctx, key, gen)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if st.Phase != InstancePhasePassed {
		t.Fatalf("phase after Job completion = %v (err=%v), want %v", st.Phase, st.LastError, InstancePhasePassed)
	}
	if f.exec.loads != 1 {
		t.Errorf("executor loads = %d, want 1", f.exec.loads)
	}

	// Verify CPU placement Job spec omits GPU selector/limit/toleration/library paths.
	cpuJob := f.server.packageCompileJob("vxpu-pkg-cpu", &pb.CompileRequest{
		Model:           "org/m",
		Artifact:        "vxpu-artifacts/org/m:v1",
		MachineKind:     "cpu:avx512",
		SoftwareVersion: "deadbeef",
		Device:          "cpu",
		Packages:        []*planpb.Package{{Name: "submod_0", Key: k1}},
	}, "vxpu-compile-requests/org/m:vxpu-pkg-cpu", Placement{}, "")
	if len(cpuJob.Spec.Template.Spec.NodeSelector) != 0 || len(cpuJob.Spec.Template.Spec.Tolerations) != 0 {
		t.Errorf("CPU job should have no GPU nodeSelector or tolerations: %+v", cpuJob.Spec.Template.Spec)
	}
	if _, hasGPU := cpuJob.Spec.Template.Spec.Containers[0].Resources.Limits[corev1.ResourceName("nvidia.com/gpu")]; hasGPU {
		t.Errorf("CPU job should not request nvidia.com/gpu")
	}
	for _, e := range cpuJob.Spec.Template.Spec.Containers[0].Env {
		if e.Name == "LD_LIBRARY_PATH" || e.Name == "LIBRARY_PATH" {
			t.Errorf("CPU job should not set %s=%q", e.Name, e.Value)
		}
	}
	if got := cpuJob.Spec.Template.Spec.Containers[0].Resources.Requests[corev1.ResourceEphemeralStorage]; got.Cmp(resource.MustParse("4Gi")) != 0 {
		t.Errorf("CPU job ephemeral-storage = %v, want 4Gi", got)
	}
}

func TestPackageBuildJob_DeduplicatesAcrossRoutersAndAlreadyExists(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	cs := fake.NewClientset()
	st, ws := newPkgTestStore(t)

	// Force the first Create from router B to collide with AlreadyExists even if Get saw NotFound.
	var creates atomic.Int32
	cs.PrependReactor("create", "jobs", func(action k8stesting.Action) (bool, runtime.Object, error) {
		creates.Add(1)
		return false, nil, nil
	})

	f1 := newPkgJobFixture(t, cs, st, ws, "nvidia-l4", "g2-standard-48")
	f2 := newPkgJobFixture(t, cs, st, ws, "nvidia-l4", "g2-standard-48")

	manifestA := pkgTestManifest("org/m", "a")
	manifestB := pkgTestManifest("org/m", "b")
	keyA, keyB := artifactKey(manifestA), artifactKey(manifestB)
	seedRunningExecutorPod(t, cs, f1.namespace, keyA, "nvidia-l4", f1.server.imageName, ws.URL(), manifestA)
	seedRunningExecutorPod(t, cs, f2.namespace, keyB, "nvidia-l4", f2.server.imageName, ws.URL(), manifestB)

	pkgKey := strings.Repeat("c", 32)
	plan := testPackagedPlan(pkgKey)

	genA := f1.server.reconciler.SetDesired(InstanceDesired{
		Key: keyA, Model: "org/m", Artifact: "vxpu-artifacts/org/m:v1",
		Request: &pb.LoadModelRequest{ManifestJson: manifestA, PlanFile: plan, AllowFallback: proto.Bool(false)},
	})
	genB := f2.server.reconciler.SetDesired(InstanceDesired{
		Key: keyB, Model: "org/m", Artifact: "vxpu-artifacts/org/m:v1",
		Request: &pb.LoadModelRequest{ManifestJson: manifestB, PlanFile: plan, AllowFallback: proto.Bool(false)},
	})

	job := waitForJob(t, ctx, cs, f1.namespace)
	time.Sleep(80 * time.Millisecond)

	jobsList, err := cs.BatchV1().Jobs(f1.namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("List jobs: %v", err)
	}
	if len(jobsList.Items) != 1 {
		t.Fatalf("jobs across two routers = %d, want 1", len(jobsList.Items))
	}
	if f1.server.reconciler.Status(keyA).Phase != InstancePhaseLoading || f2.server.reconciler.Status(keyB).Phase != InstancePhaseLoading {
		t.Fatalf("phases while active = (%v, %v), want both Loading", f1.server.reconciler.Status(keyA).Phase, f2.server.reconciler.Status(keyB).Phase)
	}

	st.putPackage("org/m", pkgKey)
	job.Status.Succeeded = 1
	if _, err := cs.BatchV1().Jobs(f1.namespace).UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}

	stA, err := f1.server.reconciler.Wait(ctx, keyA, genA)
	if err != nil || stA.Phase != InstancePhasePassed {
		t.Fatalf("router 1 Wait = (%+v, %v), want Passed", stA, err)
	}
	stB, err := f2.server.reconciler.Wait(ctx, keyB, genB)
	if err != nil || stB.Phase != InstancePhasePassed {
		t.Fatalf("router 2 Wait = (%+v, %v), want Passed", stB, err)
	}
}

func TestPackageBuildJob_RefusesFailureAndStillMissingWithoutLooping(t *testing.T) {
	cases := []struct {
		name         string
		prerecorded  bool
		markFailed   bool
		recordOnFail bool
		wantSubstr   string
		wantJobs     int
	}{
		{
			name:         "job_failed_with_recorded_failure",
			markFailed:   true,
			recordOnFail: true,
			wantSubstr:   "triton assertion failed",
			wantJobs:     1,
		},
		{
			name:       "job_failed_without_recorded_failure",
			markFailed: true,
			wantSubstr: "BackoffLimitExceeded",
			wantJobs:   1,
		},
		{
			name:       "job_succeeded_but_packages_still_missing",
			markFailed: false,
			wantSubstr: "still missing from modelstore",
			wantJobs:   1,
		},
		{
			name:        "prerecorded_failure_refuses_without_job",
			prerecorded: true,
			wantSubstr:  "previously failed",
			wantJobs:    0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()

			f := newPkgJobFixture(t, nil, nil, nil, "nvidia-l4", "g2-standard-48")
			manifest := pkgTestManifest("org/m", tc.name)
			key := artifactKey(manifest)
			seedRunningExecutorPod(t, f.clientset, f.namespace, key, "nvidia-l4", f.server.imageName, f.wsClient.URL(), manifest)

			pkgKey := strings.Repeat("d", 32)
			if tc.prerecorded {
				if err := f.wsClient.RecordCompileFailure(ctx, "org/m", &planpb.CompileFailure{
					Package: &planpb.Package{Name: "submod_0", Key: pkgKey},
					Reason:  "unsupported op",
				}); err != nil {
					t.Fatalf("RecordCompileFailure: %v", err)
				}
			}

			gen := f.server.reconciler.SetDesired(InstanceDesired{
				Key: key, Model: "org/m", Artifact: "vxpu-artifacts/org/m:v1",
				Request: &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: testPackagedPlan(pkgKey), AllowFallback: proto.Bool(false)},
			})

			if !tc.prerecorded {
				job := waitForJob(t, ctx, f.clientset, f.namespace)
				if tc.markFailed {
					if tc.recordOnFail {
						if err := f.wsClient.RecordCompileFailure(ctx, "org/m", &planpb.CompileFailure{
							Package: &planpb.Package{Name: "submod_0", Key: pkgKey},
							Reason:  "triton assertion failed",
						}); err != nil {
							t.Fatalf("RecordCompileFailure: %v", err)
						}
					}
					job.Status.Conditions = []batchv1.JobCondition{{
						Type:   batchv1.JobFailed,
						Status: corev1.ConditionTrue,
						Reason: "BackoffLimitExceeded",
					}}
				} else {
					job.Status.Succeeded = 1
				}
				if _, err := f.clientset.BatchV1().Jobs(f.namespace).UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
					t.Fatalf("UpdateStatus: %v", err)
				}
			}

			st, err := f.server.reconciler.Wait(ctx, key, gen)
			if err != nil {
				t.Fatalf("Wait: %v", err)
			}
			if st.Phase != InstancePhaseRefused {
				t.Fatalf("phase = %v, want %v", st.Phase, InstancePhaseRefused)
			}
			if st.LastError == nil || !strings.Contains(st.LastError.Error(), tc.wantSubstr) {
				t.Errorf("LastError = %v, want substring %q", st.LastError, tc.wantSubstr)
			}
			if f.exec.loads != 0 {
				t.Errorf("executor loads = %d, want 0", f.exec.loads)
			}
			jobsList, err := f.clientset.BatchV1().Jobs(f.namespace).List(ctx, metav1.ListOptions{})
			if err != nil {
				t.Fatalf("List jobs: %v", err)
			}
			if len(jobsList.Items) != tc.wantJobs {
				t.Errorf("jobs created = %d, want %d", len(jobsList.Items), tc.wantJobs)
			}
		})
	}
}

func TestPackageBuild_RaceAndArtifactSafeguards(t *testing.T) {
	t.Run("package_uploaded_between_stage_and_check_retries_without_job", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		f := newPkgJobFixture(t, nil, nil, nil, "nvidia-l4", "g2-standard-48")
		manifest := pkgTestManifest("org/m", "race")
		key := artifactKey(manifest)
		seedRunningExecutorPod(t, f.clientset, f.namespace, key, "nvidia-l4", f.server.imageName, f.wsClient.URL(), manifest)

		pkgKey := strings.Repeat("e", 32)
		f.agent.onStageMissing = func(model string, keys []string) {
			// Simulate another build uploading the package right after StagePackages failed.
			for _, k := range keys {
				f.store.putPackage(model, k)
			}
		}

		gen := f.server.reconciler.SetDesired(InstanceDesired{
			Key: key, Model: "org/m", Artifact: "vxpu-artifacts/org/m:v1",
			Request: &pb.LoadModelRequest{ManifestJson: manifest, PlanFile: testPackagedPlan(pkgKey)},
		})
		st, err := f.server.reconciler.Wait(ctx, key, gen)
		if err != nil || st.Phase != InstancePhasePassed {
			t.Fatalf("Wait = (%+v, %v), want Passed", st, err)
		}
		jobsList, _ := f.clientset.BatchV1().Jobs(f.namespace).List(ctx, metav1.ListOptions{})
		if len(jobsList.Items) != 0 {
			t.Errorf("expected no compile Job when package appeared before HasPackage, got %d", len(jobsList.Items))
		}
	})

	t.Run("separate_program_local_artifact_refused_without_publishing_target_files", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		f := newPkgJobFixture(t, nil, nil, nil, "nvidia-l4", "g2-standard-48")
		manifest := pkgTestManifest("org/target", "spec")
		key := artifactKey(manifest)
		seedRunningExecutorPod(t, f.clientset, f.namespace, key, "nvidia-l4", f.server.imageName, f.wsClient.URL(), manifest)

		verifyKey := strings.Repeat("1", 32)
		draftKey := strings.Repeat("2", 32)
		f.store.putPackage("org/target", verifyKey)
		specPlan := &planpb.PlanFile{
			TreeCommit: "deadbeef",
			Programs: []*planpb.Program{
				{
					Name:     kernelplan.ProgramNameVerify,
					Segments: []*planpb.Segment{{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: verifyKey}},
				},
				{
					Name:     kernelplan.ProgramNameDraft,
					Model:    "org/draft",
					Artifact: "/tmp/local-draft-dir",
					Segments: []*planpb.Segment{{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: draftKey}},
				},
			},
		}

		gen := f.server.reconciler.SetDesired(InstanceDesired{
			Key: key, Model: "org/target",
			Request: &pb.LoadModelRequest{ManifestJson: manifest, DecodeGraph: []byte("target-graph"), PlanFile: specPlan},
		})
		st, err := f.server.reconciler.Wait(ctx, key, gen)
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if st.Phase != InstancePhaseRefused {
			t.Fatalf("phase = %v, want %v", st.Phase, InstancePhaseRefused)
		}
		if st.LastError == nil || !strings.Contains(st.LastError.Error(), "not a modelstore reference") {
			t.Errorf("LastError = %v, want non-store artifact refusal", st.LastError)
		}
		if tags := f.store.artifactTags("org/draft"); len(tags) != 0 {
			t.Errorf("target files were published under org/draft artifact repo: %v", tags)
		}
	})

	t.Run("ensure_artifact_in_store_hashes_files_and_image", func(t *testing.T) {
		ctx := t.Context()
		_, ws := newPkgTestStore(t)
		s := NewServer(nil, "ns", "registry/vxpu-executor:v1", "")
		t.Cleanup(func() { _ = s.Close() })
		s.UseWeightStore(ws)

		manifest := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/m"},"files":{}}`
		ref1, err := s.ensureArtifactInStore(ctx, "org/m", &pb.LoadModelRequest{ManifestJson: manifest, DecodeGraph: []byte("graph-v1")})
		if err != nil {
			t.Fatalf("ensureArtifactInStore 1: %v", err)
		}
		ref2, err := s.ensureArtifactInStore(ctx, "org/m", &pb.LoadModelRequest{ManifestJson: manifest, DecodeGraph: []byte("graph-v2")})
		if err != nil {
			t.Fatalf("ensureArtifactInStore 2: %v", err)
		}
		if ref1 == ref2 {
			t.Errorf("different graphs produced colliding tag %q", ref1)
		}
		s.imageName = "registry/vxpu-executor:v2"
		ref3, err := s.ensureArtifactInStore(ctx, "org/m", &pb.LoadModelRequest{ManifestJson: manifest, DecodeGraph: []byte("graph-v1")})
		if err != nil {
			t.Fatalf("ensureArtifactInStore 3: %v", err)
		}
		if ref1 == ref3 {
			t.Errorf("different executor images produced colliding tag %q", ref1)
		}
	})
}

// fakeCompilerRPC implements pb.CompilerServer for local-agent compile tests.
type fakeCompilerRPC struct {
	pb.UnimplementedCompilerServer
	store     *pkgTestStore
	onCompile func(ctx context.Context, req *pb.CompileRequest) (*pb.CompileResponse, error)
}

func (f *fakeCompilerRPC) Compile(ctx context.Context, req *pb.CompileRequest) (*pb.CompileResponse, error) {
	if f.onCompile != nil {
		return f.onCompile(ctx, req)
	}
	var present []*planpb.Package
	for _, p := range req.GetPackages() {
		f.store.putPackage(req.GetModel(), p.GetKey())
		present = append(present, proto.CloneOf(p))
	}
	return &pb.CompileResponse{Report: &planpb.PackageReport{Present: present}}, nil
}

func TestPackageBuild_LocalAgentModeAndWaiterRetryOnLeaderFailure(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	st, ws := newPkgTestStore(t)

	compLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen compiler: %v", err)
	}
	leaderStarted := make(chan struct{})
	releaseLeader := make(chan struct{})
	var calls atomic.Int32
	fakeComp := &fakeCompilerRPC{
		store: st,
		onCompile: func(callCtx context.Context, req *pb.CompileRequest) (*pb.CompileResponse, error) {
			n := calls.Add(1)
			if n == 1 {
				close(leaderStarted)
				select {
				case <-releaseLeader:
				case <-callCtx.Done():
					return nil, status.FromContextError(callCtx.Err()).Err()
				}
				return nil, status.Error(codes.Unavailable, "transient leader failure")
			}
			var present []*planpb.Package
			for _, p := range req.GetPackages() {
				st.putPackage(req.GetModel(), p.GetKey())
				present = append(present, proto.CloneOf(p))
			}
			return &pb.CompileResponse{Report: &planpb.PackageReport{Present: present}}, nil
		},
	}
	compSrv := grpc.NewServer()
	pb.RegisterCompilerServer(compSrv, fakeComp)
	hs := health.NewServer()
	hs.SetServingStatus("", healthpb.HealthCheckResponse_SERVING)
	healthpb.RegisterHealthServer(compSrv, hs)
	go func() { _ = compSrv.Serve(compLis) }()
	t.Cleanup(func() {
		compSrv.Stop()
		_ = compLis.Close()
	})

	agentLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen agent: %v", err)
	}
	agent := &storeBackedAgent{store: st, softwareVersion: "deadbeef", compilerAddr: compLis.Addr().String()}
	agentSrv := grpc.NewServer()
	pb.RegisterAgentServer(agentSrv, agent)
	go func() { _ = agentSrv.Serve(agentLis) }()
	t.Cleanup(func() {
		agentSrv.Stop()
		_ = agentLis.Close()
	})

	agentConn, err := grpc.NewClient(agentLis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("dial agent: %v", err)
	}
	t.Cleanup(func() { _ = agentConn.Close() })
	agentClient := pb.NewAgentClient(agentConn)

	s := NewServer(nil, "ns", "registry/vxpu-executor:v42", "")
	t.Cleanup(func() { _ = s.Close() })
	s.UseWeightStore(ws)
	s.UseLocalAgent(agentLis.Addr().String())

	pkgKey := strings.Repeat("f", 32)
	req := &pb.CompileRequest{
		Model:           "org/m",
		Artifact:        "vxpu-artifacts/org/m:v1",
		Plan:            testPackagedPlan(pkgKey),
		MachineKind:     "cpu:avx512",
		SoftwareVersion: "deadbeef",
		Device:          "cpu",
		Packages:        []*planpb.Package{{Name: "submod_0", Key: pkgKey}},
		Program:         kernelplan.ProgramNameDecode,
	}

	leaderCtx, cancelLeader := context.WithCancel(ctx)
	leaderErr := make(chan error, 1)
	go func() {
		leaderErr <- s.compilePackagesViaAgent(leaderCtx, agentClient, req)
	}()

	select {
	case <-leaderStarted:
	case err := <-leaderErr:
		t.Fatalf("leader exited before starting compile: %v", err)
	}
	waiterErr := make(chan error, 1)
	go func() {
		waiterErr <- s.compilePackagesViaAgent(ctx, agentClient, req)
	}()
	time.Sleep(30 * time.Millisecond)

	// Cancel leader: waiter must NOT receive leader's cancellation and must retry on its own context.
	cancelLeader()
	if err := <-leaderErr; err == nil {
		t.Fatal("expected canceled leader to fail")
	}
	if err := <-waiterErr; err != nil {
		t.Fatalf("waiter failed after leader cancellation: %v", err)
	}
	if !st.hasPackage("org/m", pkgKey) {
		t.Fatalf("expected package %s to be uploaded to modelstore by waiter retry", pkgKey)
	}
	if calls.Load() != 2 {
		t.Errorf("compiler calls = %d, want 2 (canceled leader + waiter retry)", calls.Load())
	}
}

func TestBuildPackageCompileJob_TPU(t *testing.T) {
	s := NewServer(nil, "ns", "registry/vxpu-executor:v42", "tpu-v5-lite-podslice:2x2")
	t.Cleanup(func() { _ = s.Close() })
	s.UseWeightStore(weightstore.New("http://modelstore.local"))

	placement := PlanPlacement("tpu-v5-lite-podslice:2x2", 40_000_000_000)
	if dev, err := compileDevice("", placement); err != nil || dev != "tpu" {
		t.Errorf("compileDevice(TPU) = (%q, %v), want (tpu, nil)", dev, err)
	}
	if dev, err := compileDevice("tpu:cloud tpu v5e", placement); err != nil || dev != "tpu" {
		t.Errorf("compileDevice(tpu:cloud tpu v5e) = (%q, %v), want (tpu, nil)", dev, err)
	}

	req := &pb.CompileRequest{
		Model:           "org/m",
		Artifact:        "vxpu-artifacts/org/m:v1",
		MachineKind:     "tpu:cloud tpu v5e",
		SoftwareVersion: "deadbeef",
		Device:          "tpu",
		Packages:        []*planpb.Package{{Name: "submod_0", Key: strings.Repeat("a", 32)}},
	}
	job := s.packageCompileJob("vxpu-pkg-tpu-test", req, "http://modelstore/compile-requests/ref", placement, "")
	podSpec := job.Spec.Template.Spec
	if got := podSpec.NodeSelector[gkeTPUAcceleratorLabel]; got != "tpu-v5-lite-podslice" {
		t.Errorf("nodeSelector[%s] = %q, want tpu-v5-lite-podslice", gkeTPUAcceleratorLabel, got)
	}
	if len(podSpec.Tolerations) != 1 || podSpec.Tolerations[0].Key != string(googleTPUResource) {
		t.Errorf("TPU compile job tolerations = %+v, want %s", podSpec.Tolerations, googleTPUResource)
	}
	wantFour := resource.MustParse("4")
	if got := podSpec.Containers[0].Resources.Requests[googleTPUResource]; got.Cmp(wantFour) != 0 {
		t.Errorf("TPU compile job request = %v, want 4", got)
	}
	if got := podSpec.Containers[0].Resources.Limits[googleTPUResource]; got.Cmp(wantFour) != 0 {
		t.Errorf("TPU compile job limit = %v, want 4", got)
	}
}
