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
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/blobserver"
	"github.com/gke-labs/generation-ai/vxpu/pkg/collections"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

const testCommit = "0123456789abcdef0123"

var testManifest = `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/M","revision":"main","commit_sha":"` + testCommit + `"},` +
	`"config":{},"files":{"abc":{"size":42,"name":"model.safetensors","source":"https://huggingface.co/org/M/resolve/c/model.safetensors"}},` +
	`"tensors":{}}`

// fakeModelstore serves the routes the catalog uses for one model, org/M.
type fakeModelstore struct {
	mu sync.Mutex
	// compiled reports whether the artifact for testCommit exists.
	compiled bool
	// packagesPresent reports whether vxpu-packages manifests exist in the fake store.
	packagesPresent bool
	// failGolden causes golden lookups to fail with 503 Service Unavailable.
	failGolden bool
	// manifest is the artifact's manifest.json content (defaults to testManifest).
	manifest string
	// binding is the artifact's binding.json content (defaults to "{}").
	binding string
	// decodeGraph is the artifact's decode.pt2 content (defaults to a minimal valid pass-through pt2 archive).
	decodeGraph []byte
	// verifyGraph is the optional verify.pt2 content served by the fake modelstore.
	verifyGraph []byte
	// blobs maps content digests to blob bytes, written by the registry when storing statistics.
	blobs map[string][]byte
	// manifests maps artifact tags to manifests.
	manifests map[string][]byte
	// importGate, when non-nil, blocks /import responses until closed.
	importGate chan struct{}
	// importStarted, when non-nil, is closed when an /import request arrives.
	importStarted chan struct{}
	// commit overrides testCommit for org/M manifests when non-empty.
	commit string
	// importStatus overrides the default Ready status for /models and /models/org/m when Phase is non-empty.
	importStatus weightstore.ModelStatus
}

// registry serves the generic registry routes statistics and plans use,
// and the file route plans are read by; false if r is not one of them.
func (f *fakeModelstore) registry(w http.ResponseWriter, r *http.Request) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.blobs == nil {
		f.blobs, f.manifests = map[string][]byte{}, map[string][]byte{}
	}
	if name, file, ok := strings.Cut(strings.TrimPrefix(r.URL.Path, "/"), "/resolve/"); ok && (strings.HasPrefix(name, "vxpu-plans/") || strings.HasPrefix(name, "vxpu-golden/")) {
		if strings.HasPrefix(name, "vxpu-golden/") && f.failGolden {
			http.Error(w, "modelstore unavailable", http.StatusServiceUnavailable)
			return true
		}
		tag, title, _ := strings.Cut(file, "/")
		var m weightstore.Manifest
		if err := json.Unmarshal(f.manifests[name+":"+tag], &m); err == nil {
			for _, l := range m.Layers {
				if l.Annotations["org.opencontainers.image.title"] == title {
					_, _ = w.Write(f.blobs[l.Digest])
					return true
				}
			}
		}
		http.NotFound(w, r)
		return true
	}
	path := strings.TrimPrefix(r.URL.Path, "/v2/")
	if !strings.HasPrefix(path, "vxpu-stats/") && !strings.HasPrefix(path, "vxpu-plans/") && !strings.HasPrefix(path, "vxpu-golden/") {
		return false
	}
	switch {
	case r.Method == http.MethodPost && strings.HasSuffix(path, "/blobs/uploads/"):
		body, _ := io.ReadAll(r.Body)
		f.blobs[r.URL.Query().Get("digest")] = body
		w.WriteHeader(http.StatusCreated)
	case r.Method == http.MethodGet && strings.Contains(path, "/blobs/"):
		_, _ = w.Write(f.blobs[path[strings.LastIndex(path, "/")+1:]])
	case strings.Contains(path, "/manifests/"):
		i := strings.Index(path, "/manifests/")
		key := path[:i] + ":" + path[i+len("/manifests/"):]
		if r.Method == http.MethodPut {
			body, _ := io.ReadAll(r.Body)
			f.manifests[key] = body
			w.WriteHeader(http.StatusCreated)
		} else if m, ok := f.manifests[key]; ok {
			_, _ = w.Write(m)
		} else {
			http.NotFound(w, r)
		}
	case strings.HasSuffix(path, "/tags/list"):
		name := strings.TrimSuffix(path, "/tags/list")
		var tags []string
		for key := range f.manifests {
			if n, tag, _ := strings.Cut(key, ":"); n == name {
				tags = append(tags, tag)
			}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"name": name, "tags": tags})
	default:
		http.NotFound(w, r)
	}
	return true
}

func (f *fakeModelstore) handler(t *testing.T) http.Handler {
	defaultDecode := makePT2DecodeGraph(t, `[
		{"name": "linear_q", "target": "torch.ops.aten.linear.default", "outputs": [{"as_tensor": {"name": "linear_q"}}]},
		{"name": "linear_gate", "target": "torch.ops.aten.linear.default", "outputs": [{"as_tensor": {"name": "linear_gate"}}]}
	]`, "linear_gate")
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if f.registry(w, r) {
			return
		}
		f.mu.Lock()
		compiled := f.compiled
		commit := f.commit
		if commit == "" {
			commit = testCommit
		}
		st := f.importStatus
		if st.Phase == "" {
			st.Phase = "Ready"
		}
		if st.Repo == "" {
			st.Repo = "org/M"
		}
		if st.Revision == "" {
			st.Revision = "main"
		}
		f.mu.Unlock()
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/models/import":
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]string{"name": "org/m"}, "status": st})
		case r.Method == http.MethodGet && r.URL.Path == "/models":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"items": []map[string]any{{"metadata": map[string]string{"name": "org/m"}, "status": st, "tags": []string{st.Revision, commit}}},
			})
		case r.URL.Path == "/models/org/m":
			_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]string{"name": "org/m"}, "status": st})
		case strings.HasPrefix(r.URL.Path, "/v2/org/m/manifests/"):
			_ = json.NewEncoder(w).Encode(weightstore.Manifest{
				SchemaVersion: 2,
				Annotations:   map[string]string{weightstore.AnnotationHubCommit: commit},
				Layers:        []weightstore.Layer{{Size: max(st.BytesImported, 42)}},
			})
		case strings.HasPrefix(r.URL.Path, "/v2/vxpu-artifacts/org/m/manifests/"):
			if !compiled {
				http.NotFound(w, r)
			}
		case strings.HasPrefix(r.URL.Path, "/v2/vxpu-packages/") && strings.Contains(r.URL.Path, "/manifests/"):
			f.mu.Lock()
			present := f.packagesPresent
			f.mu.Unlock()
			if !present {
				http.NotFound(w, r)
			}
		case strings.HasPrefix(r.URL.Path, "/vxpu-artifacts/org/m/resolve/") && compiled:
			manifest, binding := testManifest, `{}`
			if f.manifest != "" {
				manifest, binding = f.manifest, f.binding
			}
			switch r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:] {
			case "manifest.json":
				_, _ = w.Write([]byte(manifest))
			case "binding.json":
				_, _ = w.Write([]byte(binding))
			case "decode.pt2":
				if f.decodeGraph != nil {
					_, _ = w.Write(f.decodeGraph)
				} else {
					_, _ = w.Write(defaultDecode)
				}
			case "verify.pt2":
				if f.verifyGraph != nil {
					_, _ = w.Write(f.verifyGraph)
				} else {
					http.NotFound(w, r)
				}
			default:
				_, _ = w.Write([]byte("graph"))
			}
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/import"):
			if f.importStarted != nil {
				select {
				case <-f.importStarted:
				default:
					close(f.importStarted)
				}
			}
			if f.importGate != nil {
				<-f.importGate
			}
			w.WriteHeader(http.StatusCreated)
		default:
			t.Logf("fake modelstore: unexpected %s %s", r.Method, r.URL.Path)
			http.NotFound(w, r)
		}
	})
}

// loadingExecutor is a fake executor that records loads and can be made
// to forget its model (as an idle keep-alive eviction does).
type loadingExecutor struct {
	pb.UnimplementedExecutorServer
	mu      sync.Mutex
	loads   int
	evicted bool
	loading bool
	// loadFailed causes GetLoad to report an asynchronous load failure until the next LoadModel.
	loadFailed bool
	// lastManifest records the manifest provided to the most recent LoadModel call.
	lastManifest string
	// lastPlan records the plan provided to the most recent LoadModel call.
	lastPlan map[string]string
	// lastPlanFile records the plan file provided to the most recent LoadModel call.
	lastPlanFile *planpb.PlanFile
	// refused counts how many LoadModel calls were rejected because of their plan.
	refused int
	// probe is what Describe returns, defaulting to a g4-standard-96 probe.
	probe string
	// emptyProbe forces Describe to return an empty HardwareJson instead of the default probe.
	emptyProbe bool
	// describeErr, when non-nil, is returned by Describe.
	describeErr error
	// describes counts how many times Describe was called on this executor.
	describes int
	// acceptAnyGraph skips the dummy "graph" DecodeGraph check when true.
	acceptAnyGraph bool
	// served records the nodes provided to the most recent ServeNodes call.
	served []string
	// servedFrom records the manifest provided to the most recent ServeNodes call.
	servedFrom string
	// readyBetween causes NewSession to fail once as loading, after which GetLoad reports READY.
	readyBetween bool
	// loadGate blocks in LoadModel until closed, if not nil.
	loadGate chan struct{}
	// loadStarted is closed when LoadModel begins, if not nil.
	loadStarted chan struct{}
	// chatFinishReason sets FinishReason on ExecuteChatResponse when non-empty.
	chatFinishReason string
}

func (e *loadingExecutor) reportedPlanHashLocked() string {
	return e.lastPlanFile.GetPlanHash()
}

// DescribeNodes: two layers of experts, each its own node, as a split
// decode step names them.
func (e *loadingExecutor) DescribeNodes(context.Context, *pb.DescribeNodesRequest) (*pb.DescribeNodesResponse, error) {
	return &pb.DescribeNodesResponse{NodesJson: `[{"name":"submod_0","kind":"dense"},` +
		`{"name":"submod_1","kind":"experts","collection":"experts","index":0,"resident_bytes":4000000000},` +
		`{"name":"submod_2","kind":"dense"},` +
		`{"name":"submod_3","kind":"experts","collection":"experts","index":1,"resident_bytes":4000000000}]`}, nil
}

func (e *loadingExecutor) ServeNodes(_ context.Context, req *pb.ServeNodesRequest) (*pb.ServeNodesResponse, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.served, e.servedFrom = req.Nodes, req.ManifestJson
	return &pb.ServeNodesResponse{Port: 7000}, nil
}

func (e *loadingExecutor) Describe(context.Context, *pb.DescribeRequest) (*pb.DescribeResponse, error) {
	e.mu.Lock()
	e.describes++
	e.mu.Unlock()
	if e.describeErr != nil {
		return nil, e.describeErr
	}
	if e.emptyProbe {
		return &pb.DescribeResponse{}, nil
	}
	if e.probe != "" {
		return &pb.DescribeResponse{HardwareJson: e.probe}, nil
	}
	return &pb.DescribeResponse{HardwareJson: `{"device":"cuda","cpu":"AMD EPYC 9B45 48-Core Processor",` +
		`"cpu_threads":96,"simd":"avx512","gpu":"NVIDIA RTX PRO 6000","gpu_memory_bytes":102005473280,"gpu_count":2}`}, nil
}

func (e *loadingExecutor) LoadModel(_ context.Context, req *pb.LoadModelRequest) (*pb.LoadModelResponse, error) {
	e.mu.Lock()
	started := e.loadStarted
	gate := e.loadGate
	e.mu.Unlock()
	if started != nil {
		select {
		case <-started:
		default:
			close(started)
		}
	}
	if gate != nil {
		<-gate
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if _, bad := req.Plan["VXPU_REFUSED"]; bad { // as the executor refuses a switch it may not take
		e.refused++
		return nil, status.Error(codes.InvalidArgument, "plan refused: VXPU_REFUSED")
	}
	if !e.acceptAnyGraph && (len(req.DecodeGraph) == 0 || !strings.Contains(req.ManifestJson, "/blobs/abc")) {
		return nil, status.Error(codes.InvalidArgument, "unexpected artifact")
	}
	e.loads++
	e.evicted = false
	e.loadFailed = false
	e.lastManifest = req.ManifestJson
	e.lastPlan = req.Plan
	e.lastPlanFile = req.PlanFile
	return &pb.LoadModelResponse{Success: true}, nil
}

const testTelemetry = `{"format":"vxpu-telemetry/1","by_kind_ms_per_step":{"dense":20,"experts":18},` +
	`"host_ops":{"decode":{"moe_experts":{"impl_ms":15}}},"experts":{"decode":{"0":{"1":5,"2":1},"1":{"3":6}}}}`

func (e *loadingExecutor) ExecuteChat(_ context.Context, req *pb.ExecuteChatRequest) (*pb.ExecuteChatResponse, error) {
	resp := &pb.ExecuteChatResponse{
		Response: &pb.ChatResponse{
			Text:            "yes",
			SessionTokens:   12,
			NewPromptTokens: 2,
			Generated:       10,
			PrefillMs:       5,
			MsPerToken:      40,
			FinishReason:    e.chatFinishReason,
		},
	}
	if req.GetTelemetry() != pb.Telemetry_TELEMETRY_NONE {
		resp.TelemetryJson = testTelemetry
	}
	return resp, nil
}

func (e *loadingExecutor) GetLoad(context.Context, *pb.GetLoadRequest) (*pb.GetLoadResponse, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.readyBetween {
		return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_READY, PlanHash: e.reportedPlanHashLocked()}, nil
	}
	if e.evicted {
		return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_NONE}, nil
	}
	if e.loadFailed {
		return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_FAILED, Error: "weights unreachable"}, nil
	}
	if e.loading {
		return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_LOADING}, nil
	}
	if e.loads == 0 {
		return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_NONE}, nil
	}
	return &pb.GetLoadResponse{State: pb.LoadState_LOAD_STATE_READY, PlanHash: e.reportedPlanHashLocked()}, nil
}

func (e *loadingExecutor) NewSession(context.Context, *pb.NewSessionRequest) (*pb.NewSessionResponse, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.readyBetween {
		e.readyBetween = false
		return nil, status.Error(codes.FailedPrecondition, "model still loading")
	}
	if e.evicted {
		return nil, status.Error(codes.FailedPrecondition, "call LoadModel first")
	}
	if e.loadFailed {
		return nil, status.Error(codes.Internal, "model load failed: weights unreachable")
	}
	if e.loading {
		return nil, status.Error(codes.FailedPrecondition, "model still loading")
	}
	return &pb.NewSessionResponse{SessionId: "s1", PlanHash: e.reportedPlanHashLocked()}, nil
}

func newCatalogServer(t *testing.T, store *fakeModelstore) (*Server, *fake.Clientset) {
	t.Helper()
	ms := httptest.NewServer(store.handler(t))
	t.Cleanup(ms.Close)
	bs, err := blobserver.NewServer(t.TempDir(), 0)
	if err != nil {
		t.Fatal(err)
	}
	clientset := fake.NewClientset()
	agent := &fakeAgent{}
	s := &Server{
		clientset:    clientset,
		namespace:    "ns",
		imageName:    "registry/vxpu-executor:v42",
		blobServer:   bs,
		weightStore:  weightstore.New(ms.URL),
		executorPort: 50051,
		peerToModel:  map[string]string{}, externalModel: map[string]string{}, modelEndpoint: map[string]string{},
		loadedTags: map[string]string{}, keyModel: map[string]modelRef{}, compileResources: defaultCompileResources(),
		compilePoll: 10 * time.Millisecond,
		flights:     collections.NewDeduplicator[string, string](),
	}
	s.reconciler = NewModelReconciler(s)
	s.reconciler.Start(t.Context())
	s.agentDialer = func(addr string) (*grpc.ClientConn, error) {
		agent.endpoint = fmt.Sprintf("127.0.0.1:%d", s.executorPort)
		return fakeAgentDialer(t, agent)(addr)
	}
	t.Cleanup(func() { _ = s.Close() })
	return s, clientset
}

func TestArtifactTag(t *testing.T) {
	for image, want := range map[string]string{
		"gcr.io/p/vxpu-executor:v42":           "0123456789ab_vxpu-executor-v42",
		"localhost:5000/vxpu-executor":         "0123456789ab_vxpu-executor-latest",
		"vxpu-executor:e2e":                    "0123456789ab_vxpu-executor-e2e",
		"registry-b/other-executor:latest":     "0123456789ab_other-executor-latest", // not the same entry as vxpu-executor:latest
		"gcr.io/p/x@sha256:" + testCommit + "": "0123456789ab_0123456789ab",
	} {
		if got := artifactTag(testCommit, image); got != want {
			t.Errorf("artifactTag(%q) = %q, want %q", image, got, want)
		}
	}
}

func TestRegisterModel_AlreadyCompiled(t *testing.T) {
	s, clientset := newCatalogServer(t, &fakeModelstore{compiled: true})
	resp, err := s.RegisterModel(t.Context(), &pb.RegisterModelRequest{Model: "org/M"})
	if err != nil {
		t.Fatalf("RegisterModel: %v", err)
	}
	if resp.Compiled || resp.Commit != testCommit || resp.Artifact != "vxpu-artifacts/org/m:0123456789ab_vxpu-executor-v42" || resp.WeightBytes != 42 {
		t.Errorf("unexpected response %+v", resp)
	}
	if jobs, _ := clientset.BatchV1().Jobs("ns").List(t.Context(), metav1.ListOptions{}); len(jobs.Items) != 0 {
		t.Errorf("no compile job expected, got %d", len(jobs.Items))
	}
}

// An empty switch would be refused by every load: registering refuses it.
func TestRegisterModel_EmptySwitchRefused(t *testing.T) {
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	_, err := s.RegisterModel(t.Context(), &pb.RegisterModelRequest{Model: "org/M", Plan: map[string]string{"VXPU_EXPERT_MAILBOXES": " "}})
	if status.Code(err) != codes.InvalidArgument {
		t.Errorf("err %v, want InvalidArgument", err)
	}
}

func TestRegisterModel_PlanGoesWithEveryLoad(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	executor := &loadingExecutor{}
	s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})

	plan := map[string]string{"VXPU_EXPERT_MAILBOXES": "1"}
	if _, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M", Plan: plan}); err != nil {
		t.Fatalf("RegisterModel: %v", err)
	}
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if !reflect.DeepEqual(executor.lastPlan, plan) {
		t.Errorf("the executor got plan %v, want %v", executor.lastPlan, plan)
	}
	// the coordinator asked the executor what it runs on (#394)
	for endpoint, info := range s.executors {
		if info.Machine == nil || info.Machine.Name != "g4-standard-96" {
			t.Errorf("executor %s: matched %+v, want g4-standard-96", endpoint, info.Machine)
		}
	}
	if len(s.executors) != 1 {
		t.Errorf("want the one executor described, got %d", len(s.executors))
	}
	// a new plan reloads the model under it; registering without one keeps it
	plan = map[string]string{"VXPU_EXPERT_MAILBOXES": "0"}
	if _, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M", Plan: plan}); err != nil {
		t.Fatalf("RegisterModel: %v", err)
	}
	if _, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M"}); err != nil {
		t.Fatalf("RegisterModel: %v", err)
	}
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if executor.loads != 2 || !reflect.DeepEqual(executor.lastPlan, plan) {
		t.Errorf("after a new plan: %d loads with plan %v, want 2 with %v", executor.loads, executor.lastPlan, plan)
	}
}

func TestLoadModel_RefusesRouterOwnedSwitches(t *testing.T) {
	s, _ := newCatalogServer(t, &fakeModelstore{})
	ctx := t.Context()

	// Every router-owned switch must be refused with InvalidArgument naming the switch.
	for _, sw := range routerOwnedSwitches {
		t.Run(sw, func(t *testing.T) {
			_, err := s.LoadModel(ctx, &pb.LoadModelRequest{
				ManifestJson: testManifest,
				Plan:         map[string]string{sw: "foo"},
			})
			if status.Code(err) != codes.InvalidArgument {
				t.Fatalf("LoadModel with router-owned switch %s: got %v, want INVALID_ARGUMENT", sw, err)
			}
			if !strings.Contains(err.Error(), sw) {
				t.Errorf("error message %q does not name switch %q", err.Error(), sw)
			}
		})
	}

	// Main's refusal of switch maps on load by artifact is preserved.
	t.Run("switch_map_refused", func(t *testing.T) {
		_, err := s.LoadModel(ctx, &pb.LoadModelRequest{
			ManifestJson: testManifest,
			Plan:         map[string]string{"VXPU_DATAFLOW": "1"},
		})
		if status.Code(err) != codes.InvalidArgument {
			t.Fatalf("LoadModel with switch map: got %v, want INVALID_ARGUMENT", err)
		}
		if !strings.Contains(err.Error(), "a plan comes with a model loaded by name") {
			t.Errorf("error message %q does not match main's switch map refusal", err.Error())
		}
	})
}

func TestLoadModel_RefusesBogusPlanHash(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{})

	req := &pb.LoadModelRequest{
		ManifestJson: testManifest,
		PlanFile: &planpb.PlanFile{
			ArtifactMd5: "0123456789abcdef0123456789abcdef",
			PlanHash:    "bogus",
		},
	}
	_, err := s.LoadModel(ctx, req)
	if status.Code(err) != codes.InvalidArgument {
		t.Fatalf("LoadModel with bogus plan_hash: got %v, want INVALID_ARGUMENT", err)
	}
	if !strings.Contains(err.Error(), "bogus") {
		t.Errorf("error message %q does not name bogus hash", err.Error())
	}
}

func startCatalogPodExecutorWithStore(t *testing.T, manifest string, executor *loadingExecutor, ms *fakeModelstore) *Server {
	t.Helper()
	ctx := t.Context()
	s, clientset := newCatalogServer(t, ms)
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen: %v", err)
	}
	srv := grpc.NewServer()
	pb.RegisterExecutorServer(srv, executor)
	go func() { _ = srv.Serve(lis) }()
	t.Cleanup(srv.Stop)
	s.executorPort = lis.Addr().(*net.TCPAddr).Port

	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "vxpu-executor-" + artifactKey(manifest), Namespace: "ns"},
		Status:     corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "127.0.0.1"},
	}
	if _, err := clientset.CoreV1().Pods("ns").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatalf("Create pod: %v", err)
	}
	return s
}

func startCatalogPodExecutor(t *testing.T, manifest string, executor *loadingExecutor) *Server {
	return startCatalogPodExecutorWithStore(t, manifest, executor, &fakeModelstore{compiled: true})
}

func TestLoadModel_EmitsPlanAndReloads(t *testing.T) {
	ctx := t.Context()
	executor := &loadingExecutor{acceptAnyGraph: true}
	s := startCatalogPodExecutor(t, testManifest, executor)
	modelKey := artifactKey(testManifest)

	baseReq := &pb.LoadModelRequest{
		ManifestJson: testManifest,
		BindingJson:  "{}",
		PrefillGraph: []byte("graph"),
	}
	if _, err := s.LoadModel(ctx, baseReq); err != nil {
		t.Fatalf("initial LoadModel: %v", err)
	}
	if baseReq.PlanFile != nil {
		t.Error("LoadModel must not mutate caller's LoadModelRequest.PlanFile")
	}
	if desired, ok := s.reconciler.Desired(modelKey); !ok || desired.Request.PlanFile != nil {
		t.Fatalf("desired state must leave PlanFile unset on no-plan load, got ok=%v plan=%v", ok, desired.Request)
	}
	if executor.loads != 1 || executor.lastPlanFile == nil || executor.lastPlanFile.PlanHash == "" {
		t.Fatalf("expected 1 load with non-empty emitted PlanHash, got loads=%d plan=%v", executor.loads, executor.lastPlanFile)
	}
	emitted := proto.CloneOf(executor.lastPlanFile)
	if st := s.ModelStatus(modelKey); st.Phase != InstancePhasePassed || st.PlanHash != emitted.PlanHash {
		t.Fatalf("status = %+v, want Phase=Passed PlanHash=%q", st, emitted.PlanHash)
	}

	diffPlan := &planpb.PlanFile{
		ArtifactMd5: "0123456789abcdef0123456789abcdef",
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
			Sites: []*planpb.PlanSite{
				{Id: "model.layers.0.attn.wq.weight", Kind: planpb.SiteKind_SITE_KIND_DENSE_GEMV, Strategy: "reference"},
			},
		}},
	}

	for _, tc := range []struct {
		name               string
		plan               *planpb.PlanFile
		wantLoads          int
		wantDesiredHasPlan bool
		wantPlanHash       string
		wantGenUnchanged   bool
	}{
		{name: "no_plan", plan: nil, wantLoads: 1, wantDesiredHasPlan: false, wantPlanHash: emitted.PlanHash, wantGenUnchanged: true},
		{name: "different_explicit_plan", plan: diffPlan, wantLoads: 2, wantDesiredHasPlan: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			prevGen := s.ModelStatus(modelKey).ObservedGeneration
			req := proto.CloneOf(baseReq)
			req.PlanFile = tc.plan
			if _, err := s.LoadModel(ctx, req); err != nil {
				t.Fatalf("LoadModel(%s): %v", tc.name, err)
			}
			if executor.loads != tc.wantLoads {
				t.Errorf("loads = %d, want %d", executor.loads, tc.wantLoads)
			}
			desired, ok := s.reconciler.Desired(modelKey)
			if !ok || (desired.Request.PlanFile != nil) != tc.wantDesiredHasPlan {
				t.Errorf("desired has PlanFile = %v, want %v", desired.Request.PlanFile != nil, tc.wantDesiredHasPlan)
			}
			st := s.ModelStatus(modelKey)
			wantHash := tc.wantPlanHash
			if wantHash == "" && tc.plan != nil {
				wantHash = tc.plan.PlanHash
			}
			if st.Phase != InstancePhasePassed || st.PlanHash != wantHash {
				t.Errorf("status = %+v, want Phase=Passed PlanHash=%q", st, wantHash)
			}
			if tc.wantGenUnchanged && st.ObservedGeneration != prevGen {
				t.Errorf("ObservedGeneration = %d, want unchanged %d", st.ObservedGeneration, prevGen)
			}
			if tc.plan == diffPlan && !proto.Equal(executor.lastPlanFile, diffPlan) {
				t.Errorf("executor did not receive new plan: got %v, want %v", executor.lastPlanFile, diffPlan)
			}
		})
	}
}

func TestLoadModel_PlanEmitWaitsForManifestRewrite(t *testing.T) {
	ctx := t.Context()
	importGate := make(chan struct{})
	importStarted := make(chan struct{})
	ms := &fakeModelstore{
		compiled:      true,
		importGate:    importGate,
		importStarted: importStarted,
	}
	executor := &loadingExecutor{acceptAnyGraph: true}
	s := startCatalogPodExecutorWithStore(t, testManifest, executor, ms)
	s.reconciler.pollInterval = 5 * time.Millisecond

	done := make(chan error, 1)
	go func() {
		_, err := s.LoadModel(ctx, &pb.LoadModelRequest{
			ManifestJson: testManifest,
			BindingJson:  "{}",
			PrefillGraph: []byte("graph"),
		})
		done <- err
	}()

	select {
	case <-importStarted:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for background manifest import to start")
	}

	// Let several poll intervals pass while weights are still downloading.
	time.Sleep(40 * time.Millisecond)
	executor.mu.Lock()
	describesDuringDownload := executor.describes
	executor.mu.Unlock()
	if describesDuringDownload != 0 {
		t.Errorf("Describe called %d times during background manifest caching, want 0", describesDuringDownload)
	}

	close(importGate)
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("LoadModel: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for LoadModel to complete")
	}

	executor.mu.Lock()
	describesAfter := executor.describes
	loads := executor.loads
	executor.mu.Unlock()
	if describesAfter != 1 {
		t.Errorf("Describe calls = %d, want 1", describesAfter)
	}
	if loads != 1 {
		t.Errorf("loads = %d, want 1", loads)
	}
	if st := s.ModelStatus(artifactKey(testManifest)); st.Phase != InstancePhasePassed || st.PlanHash == "" {
		t.Errorf("status = %+v, want Phase=Passed with non-empty PlanHash", st)
	}
}

func TestLoadModel_PlanEmitErrors(t *testing.T) {
	ctx := t.Context()

	for _, tc := range []struct {
		name       string
		executor   *loadingExecutor
		req        *pb.LoadModelRequest
		wantCode   codes.Code
		wantSubstr string
	}{
		{
			name:       "corrupt_decode_graph",
			executor:   &loadingExecutor{},
			req:        &pb.LoadModelRequest{ManifestJson: testManifest, BindingJson: "{}", DecodeGraph: []byte("not a zip")},
			wantCode:   codes.InvalidArgument,
			wantSubstr: "read segments",
		},
		{
			name:       "malformed_binding",
			executor:   &loadingExecutor{},
			req:        &pb.LoadModelRequest{ManifestJson: testManifest, BindingJson: "{not json"},
			wantCode:   codes.InvalidArgument,
			wantSubstr: "parse binding",
		},
		{
			name:       "describe_unimplemented",
			executor:   &loadingExecutor{describeErr: status.Error(codes.Unimplemented, "Describe not implemented")},
			req:        &pb.LoadModelRequest{ManifestJson: testManifest, BindingJson: "{}"},
			wantCode:   codes.FailedPrecondition,
			wantSubstr: "executor machine is not known",
		},
		{
			name:       "empty_hardware_json",
			executor:   &loadingExecutor{emptyProbe: true},
			req:        &pb.LoadModelRequest{ManifestJson: testManifest, BindingJson: "{}"},
			wantCode:   codes.FailedPrecondition,
			wantSubstr: "executor machine is not known",
		},
		{
			name:       "probe_without_gpu_or_cpu",
			executor:   &loadingExecutor{probe: `{"cpu_threads":4}`},
			req:        &pb.LoadModelRequest{ManifestJson: testManifest, BindingJson: "{}"},
			wantCode:   codes.FailedPrecondition,
			wantSubstr: "executor machine is not known",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := startCatalogPodExecutor(t, testManifest, tc.executor)
			_, err := s.LoadModel(ctx, tc.req)
			if status.Code(err) != tc.wantCode {
				t.Fatalf("code = %v, want %v (err: %v)", status.Code(err), tc.wantCode, err)
			}
			if !strings.Contains(err.Error(), tc.wantSubstr) {
				t.Errorf("error %q does not contain %q", err.Error(), tc.wantSubstr)
			}
			if tc.executor.loads != 0 {
				t.Errorf("failed emit must not load on executor: got %d loads, want 0", tc.executor.loads)
			}
			st := s.ModelStatus(artifactKey(tc.req.ManifestJson))
			if st.Phase != InstancePhaseRefused {
				t.Errorf("status phase = %v, want %v", st.Phase, InstancePhaseRefused)
			}
			if st.PlanHash != "" {
				t.Errorf("refused status PlanHash = %q, want empty", st.PlanHash)
			}
			if st.LastError == nil || !strings.Contains(st.LastError.Error(), tc.wantSubstr) {
				t.Errorf("status LastError = %v, want substring %q", st.LastError, tc.wantSubstr)
			}
		})
	}
}

func makePT2DecodeGraph(t *testing.T, nodesJSON, outputTensor string) []byte {
	t.Helper()
	var pt2Buf bytes.Buffer
	zw := zip.NewWriter(&pt2Buf)
	modelJSON := fmt.Sprintf(`{
		"schema_version": {"major": 8, "minor": 20},
		"graph_module": {
			"signature": {
				"input_specs": [{"user_input": {"arg": {"as_tensor": {"name": "input_ids"}}}}],
				"output_specs": [{"user_output": {"arg": {"as_tensor": {"name": %q}}}}]
			},
			"graph": {"nodes": %s}
		}
	}`, outputTensor, nodesJSON)
	for name, content := range map[string]string{
		"decode/archive_format":    "pt2",
		"decode/archive_version":   "0",
		"decode/models/model.json": modelJSON,
	} {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatalf("zip Create %s: %v", name, err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatalf("zip Write %s: %v", name, err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zip Close: %v", err)
	}
	return pt2Buf.Bytes()
}

func probeJSONForMachine(t *testing.T, name string) string {
	t.Helper()
	m, err := machines.Lookup(name)
	if err != nil {
		t.Fatalf("machines.Lookup(%q): %v", name, err)
	}
	data, err := json.Marshal(machines.ProbeOf(m))
	if err != nil {
		t.Fatalf("marshal probe for %q: %v", name, err)
	}
	return string(data)
}

func TestRegisterModel_PlanFileRefusedForNow(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{})

	req := &pb.RegisterModelRequest{
		Model: "org/M",
		PlanFile: &planpb.PlanFile{
			ArtifactMd5: "0123456789abcdef0123456789abcdef",
		},
	}
	_, err := s.RegisterModel(ctx, req)
	if status.Code(err) != codes.InvalidArgument {
		t.Fatalf("RegisterModel with PlanFile: got %v, want INVALID_ARGUMENT", err)
	}
	if !strings.Contains(err.Error(), "registering a model with a plan file is not supported yet") {
		t.Errorf("error message %q does not explain plan file registration is not supported yet", err.Error())
	}
}

func TestRegisterModel_RefusedPlanFailsOnce(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	executor := &loadingExecutor{}
	s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})
	if _, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M", Plan: map[string]string{"VXPU_REFUSED": "1"}}); err != nil {
		t.Fatalf("RegisterModel: %v", err)
	}
	// final, not retried: the caller sees why at once
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("a refused plan: got %v, want INVALID_ARGUMENT", err)
	}
	if executor.refused != 1 {
		t.Errorf("the refused load should not be retried, it was tried %d times", executor.refused)
	}
}

// TestNewSessionByName_PlansFromTheModelsTraffic: the coordinator places
// a model's experts from its recorded selections (#394): none before it
// has traffic, the selected ones on the GPUs after.
func TestNewSessionByName_PlansFromTheModelsTraffic(t *testing.T) {
	ctx := t.Context()
	// two layers of four 1 GB experts (testTelemetry selected experts 1
	// and 2 of layer 0, and 3 of layer 1)
	manifest := strings.Replace(testManifest, `"tensors":{}`, `"tensors":{"e":{"length":1000000000}}`, 1)
	layer := `{"w1":{"parts":[["e"],["e"],["e"],["e"]]}}`
	binding := `{"bound":{"embed":{"length":1000}},"external":{"experts":{"0":` + layer + `,"1":` + layer + `}}}`
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true, manifest: manifest, binding: binding})
	s.UseStats(1)
	executor := &loadingExecutor{}
	s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})

	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if _, placed := executor.lastPlan["VXPU_GPU_EXPERTS"]; placed {
		t.Errorf("without traffic, nothing should be placed: %v", executor.lastPlan)
	}
	s.stats.record(ctx, requestRecord{Format: requestFormat, Model: "org/M", RPC: "chat", Telemetry: json.RawMessage(testTelemetry)})

	executor.mu.Lock()
	executor.evicted = true // the next load plans again
	executor.mu.Unlock()
	_, _ = s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}) // "being reloaded"
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession after eviction: %v", err)
	}
	var placement struct {
		Gpus []struct{ Layers map[string][]int }
	}
	if err := json.Unmarshal([]byte(executor.lastPlan["VXPU_GPU_EXPERTS"]), &placement); err != nil {
		t.Fatalf("the second load should place the selected experts: %v (plan %v)", err, executor.lastPlan)
	}
	if got := placement.Gpus[0].Layers; !reflect.DeepEqual(got, map[string][]int{"0": {1, 2}, "1": {3}}) {
		t.Errorf("GPU0 holds %v, want the three selected experts", got)
	}
	explained, err := s.ExplainModel(ctx, &pb.ExplainModelRequest{Model: "org/M"})
	if err != nil || !strings.Contains(explained.PlanJson, "experts: 3 of 8") || !strings.Contains(explained.PlanJson, "g4-standard-96") {
		t.Errorf("ExplainModel: %v\n%v", err, explained)
	}
}

// TestNewSessionByName_SpreadsExpertsOverExecutors: an engine whose RAM
// holds one of two layers of experts gets the other from a free executor
// the coordinator asks to serve it, wired to its mailboxes (#394).
func TestNewSessionByName_SpreadsExpertsOverExecutors(t *testing.T) {
	ctx := t.Context()
	manifest := strings.Replace(testManifest, `"tensors":{}`, `"tensors":{"e":{"length":1000000000}}`, 1)
	layer := `{"w1":{"parts":[["e"],["e"],["e"],["e"]]}}` // 4 GB a layer
	binding := `{"bound":{"embed":{"length":1000}},"external":{"experts":{"0":` + layer + `,"1":` + layer + `}}}`
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true, manifest: manifest, binding: binding})
	// 0.85 x 26 GB - 16 GiB: room for one layer; the other machine, for both
	engine := &loadingExecutor{probe: `{"device":"cpu","cpu":"AMD EPYC 9B14","cpu_threads":8,"ram_bytes":26000000000}`}
	helper := &loadingExecutor{probe: `{"device":"cpu","cpu":"AMD EPYC 9B14","cpu_threads":60,"ram_bytes":100000000000}`}
	helperAddr := startExecutor(t, helper)
	s.UseExternalExecutors(ctx, []string{startExecutor(t, engine), helperAddr})

	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if !reflect.DeepEqual(helper.served, []string{"submod_3"}) {
		t.Errorf("the other executor should serve layer 1's experts node, served %v", helper.served)
	}
	if !strings.Contains(helper.servedFrom, "/blobs/abc") {
		t.Errorf("the expert executor should read the weights from where the engine does (the rewritten manifest): %s", helper.servedFrom)
	}
	want := map[string]string{"VXPU_REMOTE_NODES": "submod_3=tcp://127.0.0.1:7000/0"}
	if !reflect.DeepEqual(engine.lastPlan, want) {
		t.Errorf("the engine's plan: got %v, want %v", engine.lastPlan, want)
	}
	if helper.loads != 0 {
		t.Errorf("the expert executor should not be loaded as an engine: %d loads", helper.loads)
	}
	explained, err := s.ExplainModel(ctx, &pb.ExplainModelRequest{Model: "org/M"})
	if err != nil || !strings.Contains(explained.PlanJson, "serves the nodes of layers 1-1") {
		t.Errorf("ExplainModel: %v\n%v", err, explained)
	}
	// a client cannot name the node servers an engine trusts
	if _, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M", Plan: want}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("a registered plan naming expert servers: got %v, want INVALID_ARGUMENT", err)
	}
}

func TestRegisterModel_RunsCompileJob(t *testing.T) {
	store := &fakeModelstore{}
	s, clientset := newCatalogServer(t, store)
	// The "cluster": when the compile job appears, it succeeds and the
	// artifact appears in modelstore.
	ctx := t.Context()
	go func() {
		for {
			jobs, err := clientset.BatchV1().Jobs("ns").List(ctx, metav1.ListOptions{})
			if err == nil && len(jobs.Items) == 1 {
				job := jobs.Items[0]
				store.mu.Lock()
				store.compiled = true
				store.mu.Unlock()
				job.Status.Succeeded = 1
				_, _ = clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, &job, metav1.UpdateOptions{})
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
	}()
	resp, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M"})
	if err != nil {
		t.Fatalf("RegisterModel: %v", err)
	}
	if !resp.Compiled || resp.WeightBytes != 42 {
		t.Errorf("unexpected response %+v", resp)
	}
	jobs, _ := clientset.BatchV1().Jobs("ns").List(t.Context(), metav1.ListOptions{})
	if len(jobs.Items) != 1 {
		t.Fatalf("one compile job expected, got %d", len(jobs.Items))
	}
	c := jobs.Items[0].Spec.Template.Spec.Containers[0]
	args := strings.Join(append(append([]string{}, c.Command...), c.Args...), " ")
	for _, want := range []string{"python -m vxpu.compile org/M", "--tag 0123456789ab_vxpu-executor-v42", "--revision " + testCommit, "--modelstore http"} {
		if !strings.Contains(args, want) {
			t.Errorf("compile job command %q lacks %q", args, want)
		}
	}
	if c.Image != "registry/vxpu-executor:v42" {
		t.Errorf("compile job image %q, want the executor image", c.Image)
	}
}

func TestNewSessionByName_ExternalExecutor(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	executor := &loadingExecutor{}
	srv := grpc.NewServer()
	pb.RegisterExecutorServer(srv, executor)
	go func() { _ = srv.Serve(lis) }()
	defer srv.Stop()
	s.UseExternalExecutors(ctx, []string{lis.Addr().String()})

	// unregistered models are refused
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/Other"}); status.Code(err) != codes.FailedPrecondition {
		t.Errorf("unregistered model: got %v, want FAILED_PRECONDITION", err)
	}

	resp, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if err != nil {
		t.Fatalf("NewSession by name: %v", err)
	}
	modelKey, backend, err := splitSessionID(resp.SessionId)
	if err != nil || backend != "s1" {
		t.Fatalf("session id %q: %v", resp.SessionId, err)
	}
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("second NewSession: %v", err)
	}
	if executor.loads != 1 {
		t.Errorf("the artifact should be loaded once, loaded %d times", executor.loads)
	}
	// sessions route to the external executor, not to a pod
	if endpoint, err := s.executorEndpoint(ctx, modelKey); err != nil || endpoint != lis.Addr().String() {
		t.Errorf("executorEndpoint = %q, %v; want the external executor", endpoint, err)
	}
	// the executor evicts the model: the next call says it is being
	// reloaded, and the one after that loads it again
	executor.mu.Lock()
	executor.evicted = true
	executor.mu.Unlock()
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); status.Code(err) != codes.FailedPrecondition {
		t.Errorf("after eviction: got %v, want FAILED_PRECONDITION", err)
	}
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession after eviction: %v", err)
	}
	if executor.loads != 2 {
		t.Errorf("the evicted model should be loaded again, loads = %d", executor.loads)
	}
}

// startExecutor serves a fake executor on a local port.
func startExecutor(t *testing.T, executor pb.ExecutorServer) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := grpc.NewServer()
	pb.RegisterExecutorServer(srv, executor)
	go func() { _ = srv.Serve(lis) }()
	t.Cleanup(srv.Stop)
	return lis.Addr().String()
}

func TestNewSessionByName_FailedLoadIsForgotten(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	executor := &loadingExecutor{}
	s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession by name: %v", err)
	}
	// the executor's asynchronous load fails (it answers so until the next
	// LoadModel): the router forgets the placement instead of passing the
	// same error on forever, and the next request loads the model again
	executor.mu.Lock()
	executor.loadFailed = true
	executor.mu.Unlock()
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); status.Code(err) != codes.Unavailable {
		t.Errorf("after a failed load: got %v, want UNAVAILABLE", err)
	}
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession after a failed load: %v", err)
	}
	if executor.loads != 2 {
		t.Errorf("the model should be loaded again after its load failed, loads = %d", executor.loads)
	}
}

func TestNewSessionByName_LoadingStateReportsFailedPrecondition(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	executor := &loadingExecutor{loading: true}
	s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); status.Code(err) != codes.FailedPrecondition {
		t.Errorf("while loading: got %v, want FAILED_PRECONDITION", err)
	}
	executor.mu.Lock()
	executor.loading = false
	executor.mu.Unlock()
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession once ready: %v", err)
	}
}

// If the model finishes loading between NewSession and GetLoad, the router
// retries NewSession and succeeds without waiting for another polling cycle.
func TestNewSessionByName_ReadyBetweenNewSessionAndGetLoad(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	executor := &loadingExecutor{readyBetween: true}
	s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession should retry and succeed when GetLoad reports READY: %v", err)
	}
}

func TestNewSessionByName_ExternalModelstoreURL(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	executor := &loadingExecutor{}
	s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})
	s.UseExternalModelstoreURL("http://10.0.0.7:8080/")
	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
		t.Fatalf("NewSession by name: %v", err)
	}
	if !strings.Contains(executor.lastManifest, `"http://10.0.0.7:8080/blobs/abc"`) {
		t.Errorf("an external executor should fetch from the external modelstore URL; its manifest: %s", executor.lastManifest)
	}
}

func TestRegisterModel_ReplacesFinishedCompileJob(t *testing.T) {
	store := &fakeModelstore{}
	s, clientset := newCatalogServer(t, store)
	ctx := t.Context()
	// a compile that failed earlier, its Job still present (TTL 24 h)
	name := compileJobName(weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, s.imageName))
	stale := &batchv1.Job{ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "ns"},
		Status: batchv1.JobStatus{Conditions: []batchv1.JobCondition{{Type: batchv1.JobFailed, Status: corev1.ConditionTrue}}}}
	if _, err := clientset.BatchV1().Jobs("ns").Create(ctx, stale, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	// the "cluster": a fresh compile job (no conditions) succeeds and the
	// artifact appears in modelstore
	go func() {
		for {
			job, err := clientset.BatchV1().Jobs("ns").Get(ctx, name, metav1.GetOptions{})
			if err == nil && len(job.Status.Conditions) == 0 && job.Status.Succeeded == 0 {
				store.mu.Lock()
				store.compiled = true
				store.mu.Unlock()
				job.Status.Succeeded = 1
				_, _ = clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, job, metav1.UpdateOptions{})
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
	}()
	resp, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M"})
	if err != nil {
		t.Fatalf("RegisterModel with a stale failed compile job: %v", err)
	}
	if !resp.Compiled {
		t.Errorf("the model should have been compiled again, got %+v", resp)
	}
}

func TestRegisterModel_UnschedulableCompile(t *testing.T) {
	s, clientset := newCatalogServer(t, &fakeModelstore{})
	s.compileUnschedulable = 20 * time.Millisecond
	ctx := t.Context()
	name := compileJobName(weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, s.imageName))
	// the "cluster": the compile job's pod finds no node with the CPU it asks for
	go func() {
		for {
			if _, err := clientset.BatchV1().Jobs("ns").Get(ctx, name, metav1.GetOptions{}); err == nil {
				pod := &corev1.Pod{
					ObjectMeta: metav1.ObjectMeta{Name: name + "-x", Namespace: "ns", Labels: map[string]string{"vxpu.gke-labs.dev/compile": name}},
					Status: corev1.PodStatus{Phase: corev1.PodPending, Conditions: []corev1.PodCondition{{
						Type: corev1.PodScheduled, Status: corev1.ConditionFalse, Reason: corev1.PodReasonUnschedulable,
						Message: "0/1 nodes are available: 1 Insufficient cpu.", LastTransitionTime: metav1.Now()}}},
				}
				_, _ = clientset.CoreV1().Pods("ns").Create(ctx, pod, metav1.CreateOptions{})
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
	}()
	_, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M"})
	if status.Code(err) != codes.ResourceExhausted || !strings.Contains(status.Convert(err).Message(), "Insufficient cpu") {
		t.Fatalf("RegisterModel with an unschedulable compile pod: got %v, want RESOURCE_EXHAUSTED with the scheduler's reason", err)
	}
}

func TestLoadByName_DeduplicatesConcurrentLoads(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	gate := make(chan struct{})
	executor := &loadingExecutor{loadGate: gate}
	s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})

	if _, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M"}); err != nil {
		t.Fatalf("RegisterModel: %v", err)
	}

	var wg sync.WaitGroup
	var key1, key2 string
	var err1, err2 error

	wg.Add(2)
	go func() {
		defer wg.Done()
		key1, err1 = s.loadByName(ctx, "org/M", "", true)
	}()
	go func() {
		defer wg.Done()
		key2, err2 = s.loadByName(ctx, "org/M", "", true)
	}()

	time.Sleep(20 * time.Millisecond)
	close(gate)
	wg.Wait()

	if err1 != nil || err2 != nil {
		t.Fatalf("loadByName failed: err1=%v, err2=%v", err1, err2)
	}
	if key1 == "" || key1 != key2 {
		t.Errorf("keys do not match: key1=%q, key2=%q", key1, key2)
	}
	executor.mu.Lock()
	loads := executor.loads
	executor.mu.Unlock()
	if loads != 1 {
		t.Errorf("expected 1 executor load, got %d", loads)
	}
}

func TestLoadByName_WaiterContextCancelled(t *testing.T) {
	ctxLeader := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	gate := make(chan struct{})
	started := make(chan struct{})
	executor := &loadingExecutor{loadGate: gate, loadStarted: started}
	s.UseExternalExecutors(ctxLeader, []string{startExecutor(t, executor)})

	if _, err := s.RegisterModel(ctxLeader, &pb.RegisterModelRequest{Model: "org/M"}); err != nil {
		t.Fatalf("RegisterModel: %v", err)
	}

	ctxWaiter, cancelWaiter := context.WithCancel(t.Context())
	var wg sync.WaitGroup
	var leaderKey string
	var leaderErr, waiterErr error

	wg.Add(2)
	go func() {
		defer wg.Done()
		leaderKey, leaderErr = s.loadByName(ctxLeader, "org/M", "", true)
	}()

	// Wait until leader has entered LoadModel and is blocked on gate
	<-started

	go func() {
		defer wg.Done()
		_, waiterErr = s.loadByName(ctxWaiter, "org/M", "", true)
	}()

	time.Sleep(20 * time.Millisecond)
	cancelWaiter()

	time.Sleep(20 * time.Millisecond)
	close(gate)
	wg.Wait()

	if leaderErr != nil {
		t.Fatalf("leader failed: %v", leaderErr)
	}
	if leaderKey == "" {
		t.Errorf("expected non-empty leader key")
	}
	if status.Code(waiterErr) != codes.Canceled {
		t.Errorf("waiter got code %v (%v), want Canceled", status.Code(waiterErr), waiterErr)
	}
}

func TestLoadByName_UncompiledModelSharesVerdict(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: false})

	var wg sync.WaitGroup
	errs := make([]error, 4)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			_, errs[idx] = s.loadByName(ctx, "org/M", "", true)
		}(i)
	}
	wg.Wait()

	for i, err := range errs {
		if status.Code(err) != codes.FailedPrecondition {
			t.Errorf("caller %d got code %v (%v), want FailedPrecondition", i, status.Code(err), err)
		}
	}
}

func TestGoalValidation_RefusesInvalidAndUnsupported(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})

	if _, err := s.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: testManifest,
		Goal:         planpb.PlanGoal(99),
	}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("LoadModel invalid goal got code %v (%v), want InvalidArgument", status.Code(err), err)
	}
	if _, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{
		Model: "org/M",
		Goal:  planpb.PlanGoal(99),
	}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("RegisterModel invalid goal got code %v (%v), want InvalidArgument", status.Code(err), err)
	}
	if _, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{
		Model: "org/M",
		Goal:  planpb.PlanGoal_PLAN_GOAL_SPEED,
	}); status.Code(err) != codes.InvalidArgument || !strings.Contains(err.Error(), "not supported yet") {
		t.Errorf("RegisterModel speed goal got %v, want InvalidArgument with \"not supported yet\"", err)
	}
}

func TestStripPlanReplacedSwitches(t *testing.T) {
	planWithSegments := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name:     kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH}},
		}},
	}
	planWithFusedExperts := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name:     kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED}},
			Sites: []*planpb.PlanSite{
				{Id: "layer0", Kind: planpb.SiteKind_SITE_KIND_EXPERT_OP, Strategy: "fused"},
			},
		}},
	}
	planWithMailboxExperts := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name:     kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED}},
			Sites: []*planpb.PlanSite{
				{Id: "layer0", Kind: planpb.SiteKind_SITE_KIND_EXPERT_OP, Strategy: "mailbox"},
			},
		}},
	}
	planWithDefaultExperts := &planpb.PlanFile{
		Programs: []*planpb.Program{{
			Name:     kernelplan.ProgramNameDecode,
			Segments: []*planpb.Segment{{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH}},
			Sites: []*planpb.PlanSite{
				{Id: "layer0", Kind: planpb.SiteKind_SITE_KIND_EXPERT_OP, Strategy: "default"},
			},
		}},
	}

	cases := []struct {
		name     string
		switches map[string]string
		plan     *planpb.PlanFile
		want     map[string]string
	}{
		{
			name:     "empty_returns_nil",
			switches: map[string]string{},
			plan:     planWithSegments,
			want:     nil,
		},
		{
			name: "strips_segment_runtime_switches_when_segments_present",
			switches: map[string]string{
				"VXPU_SEGMENT_RUNTIME": "aoti",
				"VXPU_SPLIT_DECODE":    "1",
				"VXPU_SPLIT_COMPILE":   "1",
				"VXPU_COMPILE_MODE":    "reduce-overhead",
				"VXPU_SEGMENT_GRAPH":   "1",
			},
			plan: planWithSegments,
			want: nil,
		},
		{
			name: "strips_segment_runtime_switches_even_when_plan_has_no_segments",
			switches: map[string]string{
				"VXPU_SEGMENT_RUNTIME":      "aoti",
				"VXPU_LOWER_DECODE":         "1",
				"VXPU_AOTI_PARALLEL_BUILDS": "4",
			},
			plan: &planpb.PlanFile{},
			want: nil,
		},
		{
			name: "strips_fused_experts_when_plan_sets_expert_strategy",
			switches: map[string]string{
				"VXPU_FUSED_EXPERTS":    "0",
				"VXPU_EXPERT_MAILBOXES": "1",
				"VXPU_GPU_EXPERTS":      "{}",
			},
			plan: planWithFusedExperts,
			want: map[string]string{
				"VXPU_EXPERT_MAILBOXES": "1",
				"VXPU_GPU_EXPERTS":      "{}",
			},
		},
		{
			name: "strips_mailbox_when_plan_sets_mailbox_strategy",
			switches: map[string]string{
				"VXPU_EXPERT_MAILBOXES": "0",
				"VXPU_REMOTE_NODES":     "submod_3=tcp://127.0.0.1:7000/0",
			},
			plan: planWithMailboxExperts,
			want: map[string]string{
				"VXPU_REMOTE_NODES": "submod_3=tcp://127.0.0.1:7000/0",
			},
		},
		{
			name: "preserves_expert_switches_when_plan_uses_default_strategy",
			switches: map[string]string{
				"VXPU_FUSED_EXPERTS": "0",
			},
			plan: planWithDefaultExperts,
			want: map[string]string{"VXPU_FUSED_EXPERTS": "0"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := stripPlanReplacedSwitches(tc.switches, tc.plan)
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("stripPlanReplacedSwitches() = %#v, want %#v", got, tc.want)
			}
		})
	}
}

func TestLoadByName_PodEmitsPlanAndStagesPackages(t *testing.T) {
	ctx := t.Context()
	passThroughNodes := `[
		{"name": "linear_q", "target": "torch.ops.aten.linear.default", "outputs": [{"as_tensor": {"name": "linear_q"}}]},
		{"name": "linear_gate", "target": "torch.ops.aten.linear.default", "outputs": [{"as_tensor": {"name": "linear_gate"}}]}
	]`
	customOpsNodes := `[
		{
			"name": "fp8_linear_0",
			"target": "torch.ops.vxpu.fp8_linear.default",
			"outputs": [{"as_tensor": {"name": "fp8_linear_0"}}],
			"metadata": {"nn_module_stack": "L__self__,,Decode;L__self__model.layers.0.attn.wq_a,model.layers.0.attn.wq_a,Linear"}
		},
		{
			"name": "moe_experts_0",
			"target": "torch.ops.vxpu.moe_experts.default",
			"outputs": [{"as_tensor": {"name": "moe_experts_0"}}],
			"metadata": {"nn_module_stack": "L__self__,,Decode;L__self__model.layers.0.ffn,model.layers.0.ffn,MoE"}
		},
		{
			"name": "fp8_linear_1",
			"target": "torch.ops.vxpu.fp8_linear.default",
			"outputs": [{"as_tensor": {"name": "fp8_linear_1"}}],
			"metadata": {"nn_module_stack": "L__self__,,Decode;L__self__model.layers.0.ffn.shared_experts.w1,model.layers.0.ffn.shared_experts.w1,Linear"}
		}
	]`
	customManifest := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/M","revision":"main","commit_sha":"` + testCommit + `"},"config":{"model_type":"deepseek_v3"},"files":{"abc":{"size":42,"name":"model.safetensors","source":"https://huggingface.co/org/M/resolve/c/model.safetensors"}},"tensors":{}}`
	customBinding := `{"bound":{"model.layers.0.attn.wq_a.weight":{"shape":[16,16],"dtype":"float8_e4m3fn"}}}`
	const reportedVersion = "0123456789abcdef0123456789abcdef01234567"

	cases := []struct {
		name            string
		manifest        string
		binding         string
		decodeGraph     []byte
		machine         string
		probeOverride   string
		softwareVersion string
		registeredPlan  map[string]string
		packagesPresent bool
		stagePkgErr     error
		wantErrCode     codes.Code
		wantErrSubstr   string
		wantPlan        map[string]string
		wantStagePkgs   bool
	}{
		{
			name:            "pass_through_cpu_emits_plan_without_packages",
			manifest:        testManifest,
			binding:         "{}",
			decodeGraph:     makePT2DecodeGraph(t, passThroughNodes, "linear_gate"),
			machine:         "c3d-standard-60",
			softwareVersion: reportedVersion,
		},
		{
			name:            "custom_ops_gpu_emits_plan_and_stages_packages",
			manifest:        customManifest,
			binding:         customBinding,
			decodeGraph:     makePT2DecodeGraph(t, customOpsNodes, "fp8_linear_1"),
			machine:         "g2-standard-48",
			softwareVersion: reportedVersion,
			wantStagePkgs:   true,
		},
		{
			name:            "custom_ops_cpu_emits_plan_and_stages_packages",
			manifest:        customManifest,
			binding:         customBinding,
			decodeGraph:     makePT2DecodeGraph(t, customOpsNodes, "fp8_linear_1"),
			machine:         "c3d-standard-60",
			softwareVersion: reportedVersion,
			wantStagePkgs:   true,
		},
		{
			name:            "strips_plan_replaced_switches_preserves_other_hints",
			manifest:        testManifest,
			binding:         "{}",
			decodeGraph:     makePT2DecodeGraph(t, passThroughNodes, "linear_gate"),
			machine:         "c3d-standard-60",
			softwareVersion: reportedVersion,
			registeredPlan: map[string]string{
				"VXPU_SEGMENT_RUNTIME": "aoti",
				"VXPU_SPLIT_DECODE":    "1",
				"VXPU_COMPILE_MODE":    "reduce-overhead",
				"VXPU_SEGMENT_GRAPH":   "1",
				"VXPU_FUSED_EXPERTS":   "0",
			},
			wantPlan: map[string]string{"VXPU_FUSED_EXPERTS": "0"},
		},
		{
			name:            "strips_all_plan_replaced_switches_omits_switch_map",
			manifest:        testManifest,
			binding:         "{}",
			decodeGraph:     makePT2DecodeGraph(t, passThroughNodes, "linear_gate"),
			machine:         "c3d-standard-60",
			softwareVersion: reportedVersion,
			registeredPlan: map[string]string{
				"VXPU_SEGMENT_RUNTIME": "aoti",
				"VXPU_SPLIT_COMPILE":   "1",
			},
		},
		{
			name:            "refuses_missing_software_version_for_packaged_plan",
			manifest:        customManifest,
			binding:         customBinding,
			decodeGraph:     makePT2DecodeGraph(t, customOpsNodes, "fp8_linear_1"),
			machine:         "g2-standard-48",
			softwareVersion: "",
			wantErrCode:     codes.FailedPrecondition,
			wantErrSubstr:   "does not yet know the executor's software version",
		},
		{
			name:            "refuses_unknown_machine_probe",
			manifest:        testManifest,
			binding:         "{}",
			decodeGraph:     makePT2DecodeGraph(t, passThroughNodes, "linear_gate"),
			probeOverride:   `{"cpu_threads":4}`,
			softwareVersion: reportedVersion,
			wantErrCode:     codes.FailedPrecondition,
			wantErrSubstr:   "plan emit",
		},
		{
			name:            "refuses_corrupt_decode_graph",
			manifest:        testManifest,
			binding:         "{}",
			decodeGraph:     []byte("not-a-valid-pt2-zip"),
			machine:         "c3d-standard-60",
			softwareVersion: reportedVersion,
			wantErrCode:     codes.InvalidArgument,
			wantErrSubstr:   "plan emit",
		},
		{
			name:            "refuses_stage_packages_failure_when_packages_present",
			manifest:        customManifest,
			binding:         customBinding,
			decodeGraph:     makePT2DecodeGraph(t, customOpsNodes, "fp8_linear_1"),
			machine:         "g2-standard-48",
			softwareVersion: reportedVersion,
			packagesPresent: true,
			stagePkgErr:     status.Error(codes.FailedPrecondition, "agent has no work root"),
			wantErrCode:     codes.FailedPrecondition,
			wantErrSubstr:   "agent has no work root",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			probe := tc.probeOverride
			if probe == "" {
				probe = probeJSONForMachine(t, tc.machine)
			}
			executor := &loadingExecutor{acceptAnyGraph: true, probe: probe}
			ms := &fakeModelstore{
				compiled:        true,
				packagesPresent: tc.packagesPresent,
				manifest:        tc.manifest,
				binding:         tc.binding,
				decodeGraph:     tc.decodeGraph,
			}
			s := startCatalogPodExecutorWithStore(t, tc.manifest, executor, ms)
			agent := &fakeAgent{
				endpoint:        fmt.Sprintf("127.0.0.1:%d", s.executorPort),
				softwareVersion: tc.softwareVersion,
				stagePkgErr:     tc.stagePkgErr,
			}
			s.agentDialer = fakeAgentDialer(t, agent)

			if len(tc.registeredPlan) > 0 {
				if _, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{
					Model: "org/M",
					Plan:  tc.registeredPlan,
				}); err != nil {
					t.Fatalf("RegisterModel: %v", err)
				}
			}

			sessResp, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
			key := artifactKey(tc.manifest)
			if tc.wantErrCode != codes.OK {
				if status.Code(err) != tc.wantErrCode {
					t.Fatalf("NewSession err code = %v (%v), want %v", status.Code(err), err, tc.wantErrCode)
				}
				if tc.wantErrSubstr != "" && !strings.Contains(err.Error(), tc.wantErrSubstr) {
					t.Errorf("error %q does not contain %q", err.Error(), tc.wantErrSubstr)
				}
				if executor.loads != 0 {
					t.Errorf("executor.loads = %d, want 0 after refusal", executor.loads)
				}
				if st := s.ModelStatus(key); st.Phase != InstancePhaseRefused {
					t.Errorf("status phase = %v, want %v", st.Phase, InstancePhaseRefused)
				}
				return
			}
			if err != nil {
				t.Fatalf("NewSession: %v", err)
			}

			m, err := machines.Lookup(tc.machine)
			if err != nil {
				t.Fatalf("machines.Lookup(%q): %v", tc.machine, err)
			}
			kind, err := kernelplan.MachineKind(m)
			if err != nil {
				t.Fatalf("kernelplan.MachineKind(%q): %v", tc.machine, err)
			}
			wantPlanFile, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
				ManifestBytes: []byte(tc.manifest),
				BindingBytes:  []byte(tc.binding),
				DecodeGraph:   tc.decodeGraph,
				TreeCommit:    tc.softwareVersion,
				MachineKind:   kind,
			})
			if err != nil {
				t.Fatalf("kernelplan.PlanArtifact: %v", err)
			}

			if !proto.Equal(executor.lastPlanFile, wantPlanFile) {
				t.Errorf("emitted PlanFile mismatch:\ngot:  %v\nwant: %v", executor.lastPlanFile, wantPlanFile)
			}
			if !reflect.DeepEqual(executor.lastPlan, tc.wantPlan) {
				t.Errorf("executor.lastPlan = %#v, want %#v", executor.lastPlan, tc.wantPlan)
			}
			if desired, ok := s.reconciler.Desired(key); !ok || desired.Request.PlanFile != nil {
				t.Errorf("desired state must leave PlanFile unset, got ok=%v plan=%v", ok, desired.Request)
			}
			if st := s.ModelStatus(key); st.PlanHash != wantPlanFile.PlanHash {
				t.Errorf("ModelStatus.PlanHash = %q, want %q", st.PlanHash, wantPlanFile.PlanHash)
			}
			if sessResp.GetPlanHash() != wantPlanFile.PlanHash {
				t.Errorf("NewSession.PlanHash = %q, want %q", sessResp.GetPlanHash(), wantPlanFile.PlanHash)
			}

			wantKeys := planPackageKeys(wantPlanFile)
			agent.mu.Lock()
			stageCalls := append([]*pb.StagePackagesRequest(nil), agent.stagePkgCalls...)
			agent.mu.Unlock()
			if tc.wantStagePkgs {
				if len(wantKeys) == 0 {
					t.Fatal("test setup bug: expected packaged segments in wantPlanFile")
				}
				if len(stageCalls) != 1 {
					t.Fatalf("StagePackages calls = %d, want 1", len(stageCalls))
				}
				if stageCalls[0].Model != "org/M" || !reflect.DeepEqual(stageCalls[0].Keys, wantKeys) {
					t.Errorf("StagePackages = (%q, %v), want (%q, %v)", stageCalls[0].Model, stageCalls[0].Keys, "org/M", wantKeys)
				}
			} else if len(stageCalls) != 0 {
				t.Errorf("expected no StagePackages calls, got %d", len(stageCalls))
			}

			// A repeat NewSession reuses the loaded instance without reloading.
			if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); err != nil {
				t.Fatalf("second NewSession: %v", err)
			}
			if executor.loads != 1 {
				t.Errorf("executor.loads after second NewSession = %d, want 1", executor.loads)
			}
		})
	}
}

func TestLoadByName_ExternalExecutorEmitsPlan(t *testing.T) {
	ctx := t.Context()
	passThroughNodes := `[
		{"name": "linear_q", "target": "torch.ops.aten.linear.default", "outputs": [{"as_tensor": {"name": "linear_q"}}]},
		{"name": "linear_gate", "target": "torch.ops.aten.linear.default", "outputs": [{"as_tensor": {"name": "linear_gate"}}]}
	]`
	customOpsNodes := `[
		{
			"name": "fp8_linear_0",
			"target": "torch.ops.vxpu.fp8_linear.default",
			"outputs": [{"as_tensor": {"name": "fp8_linear_0"}}],
			"metadata": {"nn_module_stack": "L__self__,,Decode;L__self__model.layers.0.attn.wq_a,model.layers.0.attn.wq_a,Linear"}
		},
		{
			"name": "moe_experts_0",
			"target": "torch.ops.vxpu.moe_experts.default",
			"outputs": [{"as_tensor": {"name": "moe_experts_0"}}],
			"metadata": {"nn_module_stack": "L__self__,,Decode;L__self__model.layers.0.ffn,model.layers.0.ffn,MoE"}
		},
		{
			"name": "fp8_linear_1",
			"target": "torch.ops.vxpu.fp8_linear.default",
			"outputs": [{"as_tensor": {"name": "fp8_linear_1"}}],
			"metadata": {"nn_module_stack": "L__self__,,Decode;L__self__model.layers.0.ffn.shared_experts.w1,model.layers.0.ffn.shared_experts.w1,Linear"}
		}
	]`
	customManifest := `{"format":"vxpu-manifest/v1alpha1","source":{"repo":"org/M","revision":"main","commit_sha":"` + testCommit + `"},"config":{"model_type":"deepseek_v3"},"files":{"abc":{"size":42,"name":"model.safetensors","source":"https://huggingface.co/org/M/resolve/c/model.safetensors"}},"tensors":{}}`
	customBinding := `{"bound":{"model.layers.0.attn.wq_a.weight":{"shape":[16,16],"dtype":"float8_e4m3fn"}}}`

	g2ProbeWithVersion := func() string {
		m, err := machines.Lookup("g2-standard-48")
		if err != nil {
			t.Fatalf("machines.Lookup: %v", err)
		}
		p := machines.ProbeOf(m)
		p.SoftwareVersion = "0123456789abcdef0123456789abcdef01234567"
		data, err := json.Marshal(p)
		if err != nil {
			t.Fatalf("marshal probe: %v", err)
		}
		return string(data)
	}()

	cases := []struct {
		name           string
		manifest       string
		binding        string
		decodeGraph    []byte
		machine        string
		probeOverride  string
		registeredPlan map[string]string
		wantErrCode    codes.Code
		wantErrSubstr  string
		wantPlan       map[string]string
	}{
		{
			name:        "pass_through_cpu_emits_plan",
			manifest:    testManifest,
			binding:     "{}",
			decodeGraph: makePT2DecodeGraph(t, passThroughNodes, "linear_gate"),
			machine:     "c3d-standard-60",
		},
		{
			name:        "strips_plan_replaced_switches_preserves_other_hints",
			manifest:    testManifest,
			binding:     "{}",
			decodeGraph: makePT2DecodeGraph(t, passThroughNodes, "linear_gate"),
			machine:     "c3d-standard-60",
			registeredPlan: map[string]string{
				"VXPU_SEGMENT_RUNTIME": "aoti",
				"VXPU_FUSED_EXPERTS":   "0",
			},
			wantPlan: map[string]string{"VXPU_FUSED_EXPERTS": "0"},
		},
		{
			name:          "refuses_packaged_plan_without_software_version",
			manifest:      customManifest,
			binding:       customBinding,
			decodeGraph:   makePT2DecodeGraph(t, customOpsNodes, "fp8_linear_1"),
			machine:       "g2-standard-48",
			wantErrCode:   codes.FailedPrecondition,
			wantErrSubstr: "does not yet know the executor's software version",
		},
		{
			name:          "refuses_packaged_plan_without_agent_when_version_present",
			manifest:      customManifest,
			binding:       customBinding,
			decodeGraph:   makePT2DecodeGraph(t, customOpsNodes, "fp8_linear_1"),
			probeOverride: g2ProbeWithVersion,
			wantErrCode:   codes.FailedPrecondition,
			wantErrSubstr: "has no agent to stage them",
		},
		{
			name:          "refuses_unknown_hardware_probe",
			manifest:      testManifest,
			binding:       "{}",
			decodeGraph:   makePT2DecodeGraph(t, passThroughNodes, "linear_gate"),
			probeOverride: `{"cpu_threads":4}`,
			wantErrCode:   codes.FailedPrecondition,
			wantErrSubstr: "plan emit",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			probe := tc.probeOverride
			if probe == "" {
				probe = probeJSONForMachine(t, tc.machine)
			}
			executor := &loadingExecutor{acceptAnyGraph: true, probe: probe}
			ms := &fakeModelstore{
				compiled:    true,
				manifest:    tc.manifest,
				binding:     tc.binding,
				decodeGraph: tc.decodeGraph,
			}
			s, _ := newCatalogServer(t, ms)
			s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})

			if len(tc.registeredPlan) > 0 {
				if _, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{
					Model: "org/M",
					Plan:  tc.registeredPlan,
				}); err != nil {
					t.Fatalf("RegisterModel: %v", err)
				}
			}

			sessResp, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
			if tc.wantErrCode != codes.OK {
				if status.Code(err) != tc.wantErrCode {
					t.Fatalf("NewSession err code = %v (%v), want %v", status.Code(err), err, tc.wantErrCode)
				}
				if tc.wantErrSubstr != "" && !strings.Contains(err.Error(), tc.wantErrSubstr) {
					t.Errorf("error %q does not contain %q", err.Error(), tc.wantErrSubstr)
				}
				if executor.loads != 0 {
					t.Errorf("executor.loads = %d, want 0 after refusal", executor.loads)
				}
				return
			}
			if err != nil {
				t.Fatalf("NewSession: %v", err)
			}

			m, err := machines.Lookup(tc.machine)
			if err != nil {
				t.Fatalf("machines.Lookup(%q): %v", tc.machine, err)
			}
			kind, err := kernelplan.MachineKind(m)
			if err != nil {
				t.Fatalf("kernelplan.MachineKind(%q): %v", tc.machine, err)
			}
			wantPlanFile, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
				ManifestBytes: []byte(tc.manifest),
				BindingBytes:  []byte(tc.binding),
				DecodeGraph:   tc.decodeGraph,
				MachineKind:   kind,
			})
			if err != nil {
				t.Fatalf("kernelplan.PlanArtifact: %v", err)
			}

			if !proto.Equal(executor.lastPlanFile, wantPlanFile) {
				t.Errorf("emitted PlanFile mismatch:\ngot:  %v\nwant: %v", executor.lastPlanFile, wantPlanFile)
			}
			if !reflect.DeepEqual(executor.lastPlan, tc.wantPlan) {
				t.Errorf("executor.lastPlan = %#v, want %#v", executor.lastPlan, tc.wantPlan)
			}
			if sessResp.GetPlanHash() != wantPlanFile.PlanHash {
				t.Errorf("NewSession.PlanHash = %q, want %q", sessResp.GetPlanHash(), wantPlanFile.PlanHash)
			}
		})
	}

	t.Run("direct_load_preserves_supplied_plan_and_refuses_packaged_plan", func(t *testing.T) {
		executor := &loadingExecutor{acceptAnyGraph: true, probe: probeJSONForMachine(t, "c3d-standard-60")}
		s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
		s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})

		supplied := &planpb.PlanFile{
			ArtifactMd5: "abc",
			Programs: []*planpb.Program{{
				Name:     kernelplan.ProgramNameDecode,
				Segments: []*planpb.Segment{{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH}},
			}},
		}
		if err := kernelplan.EnsurePlanIdentity(supplied); err != nil {
			t.Fatalf("EnsurePlanIdentity: %v", err)
		}
		if _, err := s.loadExternalArtifact(ctx, &pb.LoadModelRequest{
			ManifestJson: testManifest,
			BindingJson:  "{}",
			PlanFile:     supplied,
		}, nil); err != nil {
			t.Fatalf("loadExternalArtifact with supplied plan: %v", err)
		}
		if !proto.Equal(executor.lastPlanFile, supplied) {
			t.Errorf("supplied PlanFile not preserved:\ngot:  %v\nwant: %v", executor.lastPlanFile, supplied)
		}

		packaged := &planpb.PlanFile{
			ArtifactMd5: "abc",
			Programs: []*planpb.Program{{
				Name: kernelplan.ProgramNameDecode,
				Segments: []*planpb.Segment{{
					Name:       "submod_0",
					Run:        planpb.SegmentRun_SEGMENT_RUN_PACKAGE,
					PackageKey: "pkg-key-1",
				}},
			}},
		}
		if err := kernelplan.EnsurePlanIdentity(packaged); err != nil {
			t.Fatalf("EnsurePlanIdentity: %v", err)
		}
		_, err := s.loadExternalArtifact(ctx, &pb.LoadModelRequest{
			ManifestJson: testManifest,
			BindingJson:  "{}",
			PlanFile:     packaged,
		}, nil)
		if status.Code(err) != codes.FailedPrecondition || !strings.Contains(err.Error(), "has no agent to stage them") {
			t.Errorf("packaged loadExternalArtifact got %v, want FailedPrecondition mentioning no agent", err)
		}

		draftPackaged := &planpb.PlanFile{
			ArtifactMd5: "abc",
			Speculation: &planpb.SpeculationPlan{
				Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
				Depth:         2,
				VerifyProgram: kernelplan.ProgramNameVerify,
				DraftProgram:  kernelplan.ProgramNameDraft,
			},
			Programs: []*planpb.Program{
				{
					Name: kernelplan.ProgramNameVerify,
					Segments: []*planpb.Segment{{
						Name: "submod_0",
						Run:  planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH,
					}},
				},
				{
					Name:        kernelplan.ProgramNameDraft,
					Artifact:    "/tmp/draft",
					ArtifactMd5: "def",
					Segments: []*planpb.Segment{{
						Name:       "submod_0",
						Run:        planpb.SegmentRun_SEGMENT_RUN_PACKAGE,
						PackageKey: "draft-pkg-key-1",
					}},
				},
			},
		}
		if err := kernelplan.EnsurePlanIdentity(draftPackaged); err != nil {
			t.Fatalf("EnsurePlanIdentity(draftPackaged): %v", err)
		}
		_, err = s.loadExternalArtifact(ctx, &pb.LoadModelRequest{
			ManifestJson: testManifest,
			BindingJson:  "{}",
			PlanFile:     draftPackaged,
		}, nil)
		if status.Code(err) != codes.FailedPrecondition || !strings.Contains(err.Error(), "has no agent to stage them") {
			t.Errorf("draft-packaged loadExternalArtifact got %v, want FailedPrecondition mentioning no agent", err)
		}
	})
}

func TestRegisterModel_LocalAgentWithoutKubernetesReturnsFailedPrecondition(t *testing.T) {
	store := &fakeModelstore{compiled: false}
	ms := httptest.NewServer(store.handler(t))
	t.Cleanup(ms.Close)

	s := NewServer(nil, "", "", "")
	s.UseLocalAgent("127.0.0.1:50052")
	s.UseWeightStore(weightstore.New(ms.URL))
	t.Cleanup(func() { _ = s.Close() })

	_, err := s.RegisterModel(t.Context(), &pb.RegisterModelRequest{Model: "org/M"})
	if status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("RegisterModel error = %v (code %v), want FailedPrecondition", err, status.Code(err))
	}
}

type stubOutcomeStore struct {
	outcomes []*planpb.BodyCompileOutcome
	listErr  error
}

func (s *stubOutcomeStore) HasPackage(context.Context, string, string) (bool, error) {
	return false, nil
}
func (s *stubOutcomeStore) RecordCompileFailure(context.Context, string, *planpb.CompileFailure) error {
	return nil
}
func (s *stubOutcomeStore) GetCompileFailure(context.Context, string, string) (*planpb.CompileFailure, error) {
	return nil, nil
}
func (s *stubOutcomeStore) ClearCompileFailure(context.Context, string, string) error {
	return nil
}
func (s *stubOutcomeStore) RecordBodyCompileOutcome(context.Context, *planpb.BodyCompileOutcome) error {
	return nil
}
func (s *stubOutcomeStore) GetBodyCompileOutcome(context.Context, string, string, string, string) (*planpb.BodyCompileOutcome, error) {
	return nil, nil
}
func (s *stubOutcomeStore) ListBodyCompileOutcomes(context.Context, string) ([]*planpb.BodyCompileOutcome, error) {
	if s.listErr != nil {
		return nil, s.listErr
	}
	return s.outcomes, nil
}

func TestEmitPlanForExecutorInfo_BodyCompileOutcomes(t *testing.T) {
	ctx := t.Context()
	m, err := machines.Lookup("g2-standard-24")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	machineKind, err := kernelplan.MachineKind(m)
	if err != nil {
		t.Fatalf("kernelplan.MachineKind: %v", err)
	}

	const swVersion = "router-sw-v1"
	info := &executorInfo{
		Machine: m,
		Probe:   &pb.Probe{SoftwareVersion: swVersion},
	}

	decodeGraph := makePT2DecodeGraph(t, `[
		{"target":"vxpu.rotary.default","inputs":[{"name":"x","arg":{"as_tensor":{"name":"input_ids"}}}],"outputs":[{"as_tensor":{"name":"rotary_0"}}],"metadata":{}}
	]`, "rotary_0")
	req := &pb.LoadModelRequest{
		ManifestJson: `{"tensors":{}}`,
		BindingJson:  `{"bound":{},"stacked":{}}`,
		DecodeGraph:  decodeGraph,
	}

	// 1. Preferred body fails -> planner selects alternative body and records body_reason.
	const failReason = "triton codegen defect on rotary"
	fallbackStore := &stubOutcomeStore{
		outcomes: []*planpb.BodyCompileOutcome{{
			Op:              "vxpu::rotary",
			Body:            "gpu-triton",
			MachineKind:     machineKind,
			SoftwareVersion: swVersion,
			Compiled:        false,
			Reason:          failReason,
		}},
	}
	planFile, err := emitPlanForExecutorInfo(ctx, info, nil, fallbackStore, req)
	if err != nil {
		t.Fatalf("emitPlanForExecutorInfo with fallback: %v", err)
	}
	sites := kernelplan.PrimaryProgram(planFile).GetSites()
	if len(sites) != 1 {
		t.Fatalf("expected 1 plan site, got %d", len(sites))
	}
	if got := sites[0].GetBody(); got != "reference" {
		t.Errorf("site body = %q, want %q", got, "reference")
	}
	if !strings.Contains(sites[0].GetBodyReason(), failReason) {
		t.Errorf("site body_reason = %q, want substring %q", sites[0].GetBodyReason(), failReason)
	}

	// 2. All applicable bodies fail -> router refuses with InvalidArgument naming the reason.
	refuseStore := &stubOutcomeStore{
		outcomes: []*planpb.BodyCompileOutcome{
			{
				Op:              "vxpu::rotary",
				Body:            "gpu-triton",
				MachineKind:     machineKind,
				SoftwareVersion: swVersion,
				Compiled:        false,
				Reason:          failReason,
			},
			{
				Op:              "vxpu::rotary",
				Body:            "reference",
				MachineKind:     machineKind,
				SoftwareVersion: swVersion,
				Compiled:        false,
				Reason:          "reference rotary failed",
			},
		},
	}
	_, err = emitPlanForExecutorInfo(ctx, info, nil, refuseStore, req)
	if status.Code(err) != codes.InvalidArgument {
		t.Fatalf("refusal error = %v (code %v), want InvalidArgument", err, status.Code(err))
	}
	if !strings.Contains(err.Error(), failReason) || !strings.Contains(err.Error(), "no alternative body available") {
		t.Errorf("refusal error = %q, want %q and no alternative body available", err.Error(), failReason)
	}

	// 3. Transient outcome store outage -> Unavailable (retryable, not refusal).
	errStore := &stubOutcomeStore{listErr: fmt.Errorf("modelstore 503")}
	_, err = emitPlanForExecutorInfo(ctx, info, nil, errStore, req)
	if status.Code(err) != codes.Unavailable {
		t.Fatalf("store outage error = %v (code %v), want Unavailable", err, status.Code(err))
	}
}

func TestFetchCatalogArtifact_VerifyGraph(t *testing.T) {
	wantVerify := []byte("verify-pt2-payload")
	for _, tc := range []struct {
		name       string
		verifyData []byte
	}{
		{name: "without_verify_pt2", verifyData: nil},
		{name: "with_verify_pt2", verifyData: wantVerify},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store := &fakeModelstore{compiled: true, verifyGraph: tc.verifyData}
			ms := httptest.NewServer(store.handler(t))
			t.Cleanup(ms.Close)

			s := NewServer(nil, "", "", "")
			s.UseWeightStore(weightstore.New(ms.URL))
			t.Cleanup(func() { _ = s.Close() })

			req, err := s.fetchCatalogArtifact(t.Context(), "org/M", "main", testCommit, "vxpu-artifacts/org/m", "tag1", nil)
			if err != nil {
				t.Fatalf("fetchCatalogArtifact: %v", err)
			}
			if string(req.GetVerifyGraph()) != string(tc.verifyData) {
				t.Fatalf("VerifyGraph = %q, want %q", req.GetVerifyGraph(), tc.verifyData)
			}
		})
	}
}

func TestRegisterModel_WeightsOnly(t *testing.T) {
	const modelBytes = int64(2_500_000_000)
	var compileCompiled bool
	var manifestGets int
	ms := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/models/import":
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"metadata":{"name":"org/m"}}`))
		case r.Method == http.MethodGet && r.URL.Path == "/models/org/m":
			_, _ = w.Write([]byte(`{"status":{"phase":"Ready","bytesImported":2500000000}}`))
		case r.Method == http.MethodGet && r.URL.Path == "/v2/org/m/manifests/main":
			manifestGets++
			_ = json.NewEncoder(w).Encode(weightstore.Manifest{
				SchemaVersion: 2,
				Layers: []weightstore.Layer{
					{Size: 1_500_000_000},
					{Size: 1_000_000_000},
				},
				Annotations: map[string]string{
					weightstore.AnnotationHubRepo:     "org/M",
					weightstore.AnnotationHubRevision: "main",
					weightstore.AnnotationHubCommit:   testCommit,
				},
			})
		case r.Method == http.MethodHead && strings.HasPrefix(r.URL.Path, "/v2/vxpu-artifacts/org/m/manifests/"):
			if !compileCompiled {
				http.NotFound(w, r)
				return
			}
			w.WriteHeader(http.StatusOK)
		default:
			t.Errorf("unexpected modelstore request: %s %s", r.Method, r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(ms.Close)

	// No Kubernetes clientset is needed for weights-only imports because no compile Job runs.
	s := NewServer(nil, "", "vxpu-executor:v1", "")
	s.UseWeightStore(weightstore.New(ms.URL))
	t.Cleanup(func() { _ = s.Close() })

	// 1. Weights-only without compiled artifact succeeds and returns empty Artifact.
	resp, err := s.RegisterModel(t.Context(), &pb.RegisterModelRequest{
		Model:       "org/M",
		WeightsOnly: true,
	})
	if err != nil {
		t.Fatalf("RegisterModel(WeightsOnly=true): %v", err)
	}
	if manifestGets != 1 {
		t.Errorf("manifest GET count = %d, want 1", manifestGets)
	}
	if resp.GetCommit() != testCommit {
		t.Errorf("Commit = %q, want %q", resp.GetCommit(), testCommit)
	}
	if resp.GetCompiled() {
		t.Errorf("Compiled = true, want false")
	}
	if resp.GetArtifact() != "" {
		t.Errorf("Artifact = %q, want empty when uncompiled", resp.GetArtifact())
	}
	if resp.GetWeightBytes() != modelBytes {
		t.Errorf("WeightBytes = %d, want %d", resp.GetWeightBytes(), modelBytes)
	}

	// 2. Weights-only when a compiled artifact already exists reports the existing artifact without recompiling.
	compileCompiled = true
	resp, err = s.RegisterModel(t.Context(), &pb.RegisterModelRequest{
		Model:       "org/M",
		WeightsOnly: true,
	})
	if err != nil {
		t.Fatalf("RegisterModel(WeightsOnly=true, existing artifact): %v", err)
	}
	if manifestGets != 2 {
		t.Errorf("manifest GET count after second weights-only call = %d, want 2", manifestGets)
	}
	wantArtifact := weightstore.ArtifactRepository("org/M") + ":" + artifactTag(testCommit, "vxpu-executor:v1")
	if resp.GetArtifact() != wantArtifact || resp.GetCompiled() {
		t.Errorf("resp = (artifact=%q compiled=%v), want (%q, false)", resp.GetArtifact(), resp.GetCompiled(), wantArtifact)
	}

	// 3. Combining WeightsOnly with Plan or Golden is rejected.
	if _, err := s.RegisterModel(t.Context(), &pb.RegisterModelRequest{
		Model:       "org/M",
		WeightsOnly: true,
		Plan:        map[string]string{"VXPU_FUSED_EXPERTS": "0"},
	}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("RegisterModel(WeightsOnly + Plan) = %v, want InvalidArgument", err)
	}
	if _, err := s.RegisterModel(t.Context(), &pb.RegisterModelRequest{
		Model:       "org/M",
		WeightsOnly: true,
		Golden:      &planpb.GoldenFile{Format: "vxpu-golden/1"},
	}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("RegisterModel(WeightsOnly + Golden) = %v, want InvalidArgument", err)
	}
}

func TestListModels(t *testing.T) {
	const (
		qwenCommit  = "1111111111111111111111111111111111111111"
		gemmaCommit = "2222222222222222222222222222222222222222"
		execImage   = "vxpu-executor:v1"
	)
	qwenTag := artifactTag(qwenCommit, execImage)
	qwenArtifact := weightstore.ArtifactRepository("Qwen/Qwen3-8B-FP8") + ":" + qwenTag

	ms := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"items": []map[string]any{
					{
						"metadata": map[string]string{"name": "qwen/qwen3-8b-fp8"},
						"status":   map[string]any{"phase": "Ready"},
						"tags":     []string{qwenCommit, "main"},
					},
					{
						"metadata": map[string]string{"name": "google/gemma-4-e4b-it"},
						"status":   map[string]any{"phase": "Ready"},
						"tags":     []string{"main", gemmaCommit},
					},
					{
						"metadata": map[string]string{"name": "org/importing"},
						"status":   map[string]any{"phase": "Importing", "repo": "org/Importing", "revision": "v2", "bytesImported": 512000000},
					},
					{
						"metadata": map[string]string{"name": "vxpu-artifacts/qwen/qwen3-8b-fp8"},
						"status":   map[string]any{"phase": "Ready"},
						"tags":     []string{qwenTag},
					},
					{
						"metadata": map[string]string{"name": "vxpu-artifacts/google/gemma-4-e4b-it"},
						"status":   map[string]any{"phase": "Ready"},
						"tags":     []string{"stale-other-image-tag"},
					},
					{
						"metadata": map[string]string{"name": "vxpu-plans/qwen/qwen3-8b-fp8"},
						"status":   map[string]any{"phase": "Ready"},
						"tags":     []string{"latest"},
					},
					{
						"metadata": map[string]string{"name": "vxpu-body-outcomes"},
						"status":   map[string]any{"phase": "Ready"},
						"tags":     []string{"t1"},
					},
				},
			})
		case "/v2/qwen/qwen3-8b-fp8/manifests/main", "/v2/qwen/qwen3-8b-fp8/manifests/" + qwenCommit:
			_ = json.NewEncoder(w).Encode(weightstore.Manifest{
				SchemaVersion: 2,
				Layers:        []weightstore.Layer{{Size: 8_500_000_000}},
				Annotations: map[string]string{
					weightstore.AnnotationHubRepo:     "Qwen/Qwen3-8B-FP8",
					weightstore.AnnotationHubRevision: "main",
					weightstore.AnnotationHubCommit:   qwenCommit,
				},
			})
		case "/v2/google/gemma-4-e4b-it/manifests/main", "/v2/google/gemma-4-e4b-it/manifests/" + gemmaCommit:
			_ = json.NewEncoder(w).Encode(weightstore.Manifest{
				SchemaVersion: 2,
				Layers:        []weightstore.Layer{{Size: 4_200_000_000}},
				Annotations: map[string]string{
					weightstore.AnnotationHubRepo:     "google/gemma-4-e4b-it",
					weightstore.AnnotationHubRevision: "main",
					weightstore.AnnotationHubCommit:   gemmaCommit,
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(ms.Close)

	s := NewServer(nil, "", execImage, "")
	s.UseWeightStore(weightstore.New(ms.URL))
	t.Cleanup(func() { _ = s.Close() })

	// Simulate an active serving executor instance for Qwen/Qwen3-8B-FP8.
	s.mu.Lock()
	s.keyModel["inst-qwen"] = modelRef{Model: "Qwen/Qwen3-8B-FP8", Commit: qwenCommit, Artifact: qwenArtifact}
	s.modelEndpoint["inst-qwen"] = "10.0.0.5:50051"
	s.models["inst-qwen"] = modelState{standing: standingPassed}
	s.mu.Unlock()

	resp, err := s.ListModels(t.Context(), &pb.ListModelsRequest{})
	if err != nil {
		t.Fatalf("ListModels: %v", err)
	}
	if len(resp.GetModels()) != 3 {
		t.Fatalf("len(Models) = %d, want 3 (got %+v)", len(resp.GetModels()), resp.GetModels())
	}

	// Deterministic alphabetical ordering (case-insensitive): google/gemma-4-e4b-it, org/Importing, Qwen/Qwen3-8B-FP8.
	gemma := resp.Models[0]
	if gemma.GetModel() != "google/gemma-4-e4b-it" || gemma.GetRevision() != "main" || gemma.GetCommit() != gemmaCommit {
		t.Errorf("models[0] identity = %+v", gemma)
	}
	if !gemma.GetWeightsImported() || gemma.GetCompiled() || gemma.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_NOT_LOADED {
		t.Errorf("models[0] state = (imported=%v compiled=%v phase=%v), want (true, false, NOT_LOADED)",
			gemma.GetWeightsImported(), gemma.GetCompiled(), gemma.GetPhase())
	}

	importing := resp.Models[1]
	if importing.GetModel() != "org/Importing" || importing.GetRevision() != "v2" || importing.GetWeightsImported() || importing.GetImportPhase() != "Importing" {
		t.Errorf("models[1] = %+v, want importing org/Importing@v2", importing)
	}

	qwen := resp.Models[2]
	if qwen.GetModel() != "Qwen/Qwen3-8B-FP8" || qwen.GetCommit() != qwenCommit || !qwen.GetCompiled() || qwen.GetArtifact() != qwenArtifact {
		t.Errorf("models[2] identity/artifact = %+v", qwen)
	}
	if qwen.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_PASSED || qwen.GetActiveExecutors() != 1 || qwen.GetServingExecutors() != 1 {
		t.Errorf("models[2] serving = (phase=%v active=%d serving=%d), want (PASSED, 1, 1)",
			qwen.GetPhase(), qwen.GetActiveExecutors(), qwen.GetServingExecutors())
	}

	// Without modelstore configured, ListModels still succeeds and returns any in-memory models.
	noStore := NewServer(nil, "", execImage, "")
	t.Cleanup(func() { _ = noStore.Close() })
	emptyResp, err := noStore.ListModels(t.Context(), &pb.ListModelsRequest{})
	if err != nil {
		t.Fatalf("ListModels without modelstore: %v", err)
	}
	if len(emptyResp.GetModels()) != 0 {
		t.Errorf("expected empty model list without modelstore, got %+v", emptyResp.GetModels())
	}
}

func TestListModels_DistinctCommitsAndArtifacts(t *testing.T) {
	const (
		commit1   = "1111111111111111111111111111111111111111"
		commit2   = "2222222222222222222222222222222222222222"
		execImage = "vxpu-executor:v2"
	)

	t.Run("modelstore_uncompiled_commit_does_not_absorb_router_different_commit", func(t *testing.T) {
		ms := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/models":
				_ = json.NewEncoder(w).Encode(map[string]any{
					"items": []map[string]any{
						{
							"metadata": map[string]string{"name": "org/model"},
							"status":   map[string]any{"phase": "Ready"},
							"tags":     []string{"main"},
						},
					},
				})
			case "/v2/org/model/manifests/main":
				_ = json.NewEncoder(w).Encode(weightstore.Manifest{
					SchemaVersion: 2,
					Layers:        []weightstore.Layer{{Size: 1_000_000_000}},
					Annotations: map[string]string{
						weightstore.AnnotationHubRepo:     "org/model",
						weightstore.AnnotationHubRevision: "main",
						weightstore.AnnotationHubCommit:   commit1,
					},
				})
			default:
				http.NotFound(w, r)
			}
		}))
		t.Cleanup(ms.Close)

		s := NewServer(nil, "", execImage, "")
		s.UseWeightStore(weightstore.New(ms.URL))
		t.Cleanup(func() { _ = s.Close() })

		art2 := "vxpu-artifacts/org/model:c2_old_img"
		s.mu.Lock()
		s.keyModel["inst-c2"] = modelRef{Model: "org/model", Commit: commit2, Artifact: art2}
		s.modelEndpoint["inst-c2"] = "10.0.0.9:50051"
		s.models["inst-c2"] = modelState{standing: standingPassed}
		s.mu.Unlock()

		resp, err := s.ListModels(t.Context(), &pb.ListModelsRequest{})
		if err != nil {
			t.Fatalf("ListModels: %v", err)
		}
		if len(resp.GetModels()) != 2 {
			t.Fatalf("len(Models) = %d, want 2 (got %+v)", len(resp.GetModels()), resp.GetModels())
		}

		// Router-only row (Revision == "") sorts before "main".
		c2Row, c1Row := resp.Models[0], resp.Models[1]
		if c2Row.GetCommit() != commit2 || c2Row.GetArtifact() != art2 || !c2Row.GetCompiled() ||
			c2Row.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_PASSED || c2Row.GetServingExecutors() != 1 {
			t.Errorf("commit2 row = %+v, want compiled & serving artifact %q", c2Row, art2)
		}
		if c1Row.GetRevision() != "main" || c1Row.GetCommit() != commit1 || c1Row.GetCompiled() || c1Row.GetArtifact() != "" ||
			c1Row.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_NOT_LOADED || c1Row.GetActiveExecutors() != 0 {
			t.Errorf("commit1 row = %+v, want uncompiled idle main row", c1Row)
		}
	})

	t.Run("multiple_artifacts_without_modelstore_remain_distinct", func(t *testing.T) {
		s := NewServer(nil, "", execImage, "")
		t.Cleanup(func() { _ = s.Close() })

		art1 := "vxpu-artifacts/org/model:art1"
		art2 := "vxpu-artifacts/org/model:art2"
		s.mu.Lock()
		s.keyModel["inst-1"] = modelRef{Model: "org/model", Commit: commit1, Artifact: art1}
		s.modelEndpoint["inst-1"] = "10.0.0.1:50051"
		s.models["inst-1"] = modelState{standing: standingPassed}
		s.keyModel["inst-2"] = modelRef{Model: "org/model", Commit: commit2, Artifact: art2}
		s.modelEndpoint["inst-2"] = "10.0.0.2:50051"
		s.models["inst-2"] = modelState{standing: standingRefused}
		s.mu.Unlock()

		resp, err := s.ListModels(t.Context(), &pb.ListModelsRequest{})
		if err != nil {
			t.Fatalf("ListModels: %v", err)
		}
		if len(resp.GetModels()) != 2 {
			t.Fatalf("len(Models) = %d, want 2 (got %+v)", len(resp.GetModels()), resp.GetModels())
		}
		m1, m2 := resp.Models[0], resp.Models[1]
		if m1.GetCommit() != commit1 || m1.GetArtifact() != art1 || m1.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_PASSED ||
			m1.GetActiveExecutors() != 1 || m1.GetServingExecutors() != 1 {
			t.Errorf("models[0] = %+v, want commit1/art1 PASSED (1/1)", m1)
		}
		if m2.GetCommit() != commit2 || m2.GetArtifact() != art2 || m2.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_REFUSED ||
			m2.GetActiveExecutors() != 1 || m2.GetServingExecutors() != 0 {
			t.Errorf("models[1] = %+v, want commit2/art2 REFUSED (1/0)", m2)
		}
	})
}

func newCatalogServerWithClientset(t *testing.T, storeURL string, clientset *fake.Clientset) *Server {
	t.Helper()
	bs, err := blobserver.NewServer(t.TempDir(), 0)
	if err != nil {
		t.Fatal(err)
	}
	agent := &fakeAgent{}
	s := &Server{
		clientset:            clientset,
		namespace:            "ns",
		imageName:            "registry/vxpu-executor:v42",
		blobServer:           bs,
		weightStore:          weightstore.New(storeURL),
		executorPort:         50051,
		peerToModel:          map[string]string{},
		externalModel:        map[string]string{},
		modelEndpoint:        map[string]string{},
		loadedTags:           map[string]string{},
		keyModel:             map[string]modelRef{},
		compileResources:     defaultCompileResources(),
		compilePoll:          10 * time.Millisecond,
		compileUnschedulable: 5 * time.Minute,
		compileFailureTTL:    defaultCompileFailureTTL,
		flights:              collections.NewDeduplicator[string, string](),
	}
	s.reconciler = NewModelReconciler(s)
	s.reconciler.Start(t.Context())
	s.agentDialer = func(addr string) (*grpc.ClientConn, error) {
		agent.endpoint = fmt.Sprintf("127.0.0.1:%d", s.executorPort)
		return fakeAgentDialer(t, agent)(addr)
	}
	t.Cleanup(func() { _ = s.Close() })
	return s
}

func TestNewSessionByName_AutoCompilesOnMissingArtifact(t *testing.T) {
	for _, tc := range []struct {
		name     string
		external bool
	}{
		{name: "pod_executor", external: false},
		{name: "external_executor", external: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			store := &fakeModelstore{compiled: false}
			executor := &loadingExecutor{acceptAnyGraph: true}
			var (
				s         *Server
				clientset *fake.Clientset
			)
			if tc.external {
				s, clientset = newCatalogServer(t, store)
				s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})
			} else {
				s = startCatalogPodExecutorWithStore(t, testManifest, executor, store)
				clientset = s.clientset.(*fake.Clientset)
			}

			// First NewSession sees weights in modelstore without an artifact for v42:
			// creates the compile Job immediately and returns a retryable "still loading" status.
			_, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
			if status.Code(err) != codes.FailedPrecondition {
				t.Fatalf("first NewSession code = %v (%v), want FailedPrecondition", status.Code(err), err)
			}
			msg := status.Convert(err).Message()
			if !strings.Contains(msg, "still loading") || !strings.Contains(msg, "compiling artifact for executor image registry/vxpu-executor:v42") {
				t.Fatalf("first NewSession message = %q, want retryable compiling status", msg)
			}

			repo := weightstore.ArtifactRepository("org/M")
			tag := artifactTag(testCommit, s.imageName)
			jobName := compileJobName(repo, tag)
			job, err := clientset.BatchV1().Jobs("ns").Get(ctx, jobName, metav1.GetOptions{})
			if err != nil {
				t.Fatalf("expected compile job %s to be created synchronously: %v", jobName, err)
			}
			c := job.Spec.Template.Spec.Containers[0]
			if c.Image != "registry/vxpu-executor:v42" {
				t.Errorf("compile job image = %q, want registry/vxpu-executor:v42", c.Image)
			}
			wantAnnotations := map[string]string{
				"vxpu.gke-labs.dev/model":    "org/M",
				"vxpu.gke-labs.dev/commit":   testCommit,
				"vxpu.gke-labs.dev/artifact": repo + ":" + tag,
				"vxpu.gke-labs.dev/image":    "registry/vxpu-executor:v42",
			}
			for k, want := range wantAnnotations {
				if got := job.Annotations[k]; got != want {
					t.Errorf("annotation %s = %q, want %q", k, got, want)
				}
			}

			// Polling again while compile is still running returns the same retryable
			// status and does not create another Job.
			_, err = s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
			if status.Code(err) != codes.FailedPrecondition || !strings.Contains(status.Convert(err).Message(), "still loading") {
				t.Fatalf("second NewSession while compiling = %v, want retryable FailedPrecondition", err)
			}
			jobs, err := clientset.BatchV1().Jobs("ns").List(ctx, metav1.ListOptions{})
			if err != nil || len(jobs.Items) != 1 {
				t.Fatalf("jobs = %d (err=%v), want 1", len(jobs.Items), err)
			}

			// Once the compile Job publishes the artifact and succeeds, NewSession
			// loads and serves the model seamlessly.
			store.mu.Lock()
			store.compiled = true
			store.mu.Unlock()
			job.Status.Succeeded = 1
			if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
				t.Fatalf("UpdateStatus: %v", err)
			}

			resp, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
			if err != nil {
				t.Fatalf("NewSession after compile succeeded: %v", err)
			}
			if resp.GetSessionId() == "" {
				t.Errorf("expected non-empty session id")
			}
			if executor.loads != 1 {
				t.Errorf("executor loads = %d, want 1", executor.loads)
			}
		})
	}
}

func TestLoadByName_AutoCompileDeduplicatesConcurrentCalls(t *testing.T) {
	for _, tc := range []struct {
		name     string
		external bool
	}{
		{name: "pod_executor", external: false},
		{name: "external_executor", external: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			store := &fakeModelstore{compiled: false}
			s, clientset := newCatalogServer(t, store)
			if tc.external {
				s.UseExternalExecutors(ctx, []string{startExecutor(t, &loadingExecutor{})})
			}

			var wg sync.WaitGroup
			errs := make([]error, 6)
			for i := range errs {
				wg.Add(1)
				go func(idx int) {
					defer wg.Done()
					_, errs[idx] = s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
				}(i)
			}
			wg.Wait()

			for i, err := range errs {
				if status.Code(err) != codes.FailedPrecondition {
					t.Errorf("caller %d code = %v (%v), want FailedPrecondition", i, status.Code(err), err)
				}
				if !strings.Contains(status.Convert(err).Message(), "still loading") {
					t.Errorf("caller %d message = %q, want retryable still loading status", i, status.Convert(err).Message())
				}
			}

			jobName := compileJobName(weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, s.imageName))
			job, err := clientset.BatchV1().Jobs("ns").Get(ctx, jobName, metav1.GetOptions{})
			if err != nil {
				t.Fatalf("compile job %s not found: %v", jobName, err)
			}
			jobs, err := clientset.BatchV1().Jobs("ns").List(ctx, metav1.ListOptions{})
			if err != nil || len(jobs.Items) != 1 {
				t.Fatalf("compile jobs = %d (err=%v), want 1", len(jobs.Items), err)
			}

			// A concurrent RegisterModel attaches to the already-running auto-compile
			// Job rather than starting a second Job.
			regDone := make(chan error, 1)
			go func() {
				resp, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M"})
				if err == nil && !resp.Compiled {
					err = fmt.Errorf("expected Compiled=true, got %+v", resp)
				}
				regDone <- err
			}()

			time.Sleep(30 * time.Millisecond)
			store.mu.Lock()
			store.compiled = true
			store.mu.Unlock()
			job.Status.Succeeded = 1
			if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
				t.Fatalf("UpdateStatus: %v", err)
			}

			select {
			case err := <-regDone:
				if err != nil {
					t.Fatalf("RegisterModel attached to auto-compile failed: %v", err)
				}
			case <-time.After(2 * time.Second):
				t.Fatal("timed out waiting for RegisterModel to complete")
			}

			jobs, err = clientset.BatchV1().Jobs("ns").List(ctx, metav1.ListOptions{})
			if err != nil || len(jobs.Items) != 1 {
				t.Fatalf("compile jobs after RegisterModel = %d (err=%v), want 1", len(jobs.Items), err)
			}
		})
	}
}

func TestLoadByName_AutoCompileFailurePropagatesAndBacksOff(t *testing.T) {
	ctx := t.Context()
	store := &fakeModelstore{compiled: false}
	s, clientset := newCatalogServer(t, store)
	s.compileFailureTTL = time.Minute
	s.compileUnschedulable = time.Minute

	// Trigger compile Job.
	_, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.FailedPrecondition || !strings.Contains(status.Convert(err).Message(), "still loading") {
		t.Fatalf("initial NewSession = %v, want retryable FailedPrecondition", err)
	}

	jobName := compileJobName(weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, s.imageName))
	job, err := clientset.BatchV1().Jobs("ns").Get(ctx, jobName, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Get compile job: %v", err)
	}

	// An unschedulable compile pod past compileUnschedulable surfaces ResourceExhausted.
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      jobName + "-pod",
			Namespace: "ns",
			Labels:    map[string]string{"vxpu.gke-labs.dev/compile": jobName},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodPending,
			Conditions: []corev1.PodCondition{{
				Type:               corev1.PodScheduled,
				Status:             corev1.ConditionFalse,
				Reason:             corev1.PodReasonUnschedulable,
				Message:            "0/1 nodes are available: 1 Insufficient cpu.",
				LastTransitionTime: metav1.NewTime(time.Now().Add(-2 * time.Minute)),
			}},
		},
	}
	if _, err := clientset.CoreV1().Pods("ns").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatalf("Create pod: %v", err)
	}
	_, err = s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.ResourceExhausted || !strings.Contains(status.Convert(err).Message(), "Insufficient cpu") {
		t.Fatalf("unschedulable compile NewSession = %v, want ResourceExhausted with scheduler reason", err)
	}
	if err := clientset.CoreV1().Pods("ns").Delete(ctx, pod.Name, metav1.DeleteOptions{}); err != nil {
		t.Fatalf("Delete pod: %v", err)
	}

	// Mark the Job failed with a recent LastTransitionTime (within backoff).
	job.Status.Conditions = []batchv1.JobCondition{{
		Type:               batchv1.JobFailed,
		Status:             corev1.ConditionTrue,
		Reason:             "BackoffLimitExceeded",
		LastTransitionTime: metav1.NewTime(time.Now()),
	}}
	if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus failed: %v", err)
	}

	_, err = s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.Internal || !strings.Contains(status.Convert(err).Message(), "BackoffLimitExceeded") {
		t.Fatalf("NewSession after compile failure = %v, want Internal containing BackoffLimitExceeded", err)
	}
	if strings.Contains(status.Convert(err).Message(), "still loading") {
		t.Errorf("compile failure must not match retryable still loading status: %q", status.Convert(err).Message())
	}

	// Another call within compileFailureTTL reports the failure and leaves the Job intact.
	_, err = s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.Internal {
		t.Fatalf("repeated NewSession within backoff = %v, want Internal", err)
	}
	currentJob, err := clientset.BatchV1().Jobs("ns").Get(ctx, jobName, metav1.GetOptions{})
	if err != nil || len(currentJob.Status.Conditions) == 0 {
		t.Fatalf("failed job should not be replaced during backoff (err=%v, job=%+v)", err, currentJob)
	}

	// Move LastTransitionTime past compileFailureTTL: next NewSession replaces the failed Job.
	currentJob.Status.Conditions[0].LastTransitionTime = metav1.NewTime(time.Now().Add(-2 * time.Minute))
	if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, currentJob, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus expired: %v", err)
	}
	_, err = s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.FailedPrecondition || !strings.Contains(status.Convert(err).Message(), "still loading") {
		t.Fatalf("NewSession after backoff expiry = %v, want retryable FailedPrecondition", err)
	}
	replaced, err := clientset.BatchV1().Jobs("ns").Get(ctx, jobName, metav1.GetOptions{})
	if err != nil || len(replaced.Status.Conditions) != 0 {
		t.Fatalf("expected fresh replacement compile job without Failed condition (err=%v, job=%+v)", err, replaced)
	}

	// A stale succeeded Job whose artifact is missing in modelstore is replaced cleanly.
	replaced.Status.Succeeded = 1
	if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, replaced, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus succeeded: %v", err)
	}
	_, err = s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.FailedPrecondition || !strings.Contains(status.Convert(err).Message(), "still loading") {
		t.Fatalf("NewSession with stale completed job = %v, want retryable FailedPrecondition", err)
	}
	recreated, err := clientset.BatchV1().Jobs("ns").Get(ctx, jobName, metav1.GetOptions{})
	if err != nil || recreated.Status.Succeeded != 0 {
		t.Fatalf("expected stale completed job to be replaced (err=%v, succeeded=%d)", err, recreated.Status.Succeeded)
	}

	// A terminating Job returns retryable compiling status without deleting or recreating.
	now := metav1.Now()
	recreated.DeletionTimestamp = &now
	if _, err := clientset.BatchV1().Jobs("ns").Update(ctx, recreated, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("Update DeletionTimestamp: %v", err)
	}
	_, err = s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.FailedPrecondition || !strings.Contains(status.Convert(err).Message(), "still loading") {
		t.Fatalf("NewSession with terminating job = %v, want retryable FailedPrecondition", err)
	}
}

func TestLoadByName_AutoCompileMultiRouterSharesJobAndBackoff(t *testing.T) {
	ctx := t.Context()
	store := &fakeModelstore{compiled: false}
	ms := httptest.NewServer(store.handler(t))
	t.Cleanup(ms.Close)

	clientset := fake.NewClientset()
	router1 := newCatalogServerWithClientset(t, ms.URL, clientset)
	router2 := newCatalogServerWithClientset(t, ms.URL, clientset)

	// Router 1 starts the compile Job.
	_, err := router1.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.FailedPrecondition || !strings.Contains(status.Convert(err).Message(), "still loading") {
		t.Fatalf("router1 NewSession = %v, want retryable FailedPrecondition", err)
	}

	// Router 2 (another replica or a restarted router) observes the same running
	// Job without creating a duplicate.
	_, err = router2.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.FailedPrecondition || !strings.Contains(status.Convert(err).Message(), "still loading") {
		t.Fatalf("router2 NewSession = %v, want retryable FailedPrecondition", err)
	}
	jobs, err := clientset.BatchV1().Jobs("ns").List(ctx, metav1.ListOptions{})
	if err != nil || len(jobs.Items) != 1 {
		t.Fatalf("jobs = %d (err=%v), want 1", len(jobs.Items), err)
	}

	// The Job fails recently: Router 2 sees the failure from Kubernetes and honors
	// the backoff window instead of deleting and recreating the Job.
	jobName := compileJobName(weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, router1.imageName))
	job := &jobs.Items[0]
	job.Status.Conditions = []batchv1.JobCondition{{
		Type:               batchv1.JobFailed,
		Status:             corev1.ConditionTrue,
		Reason:             "BackoffLimitExceeded",
		LastTransitionTime: metav1.NewTime(time.Now()),
	}}
	if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus failed: %v", err)
	}
	_, err = router2.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.Internal || !strings.Contains(status.Convert(err).Message(), "BackoffLimitExceeded") {
		t.Fatalf("router2 NewSession during backoff = %v, want Internal with BackoffLimitExceeded", err)
	}
	currentJob, err := clientset.BatchV1().Jobs("ns").Get(ctx, jobName, metav1.GetOptions{})
	if err != nil || len(currentJob.Status.Conditions) == 0 {
		t.Fatalf("router2 must not replace failed job during backoff (err=%v, job=%+v)", err, currentJob)
	}

	// Once the failure condition ages past compileFailureTTL, Router 2 replaces it.
	currentJob.Status.Conditions[0].LastTransitionTime = metav1.NewTime(time.Now().Add(-2 * time.Minute))
	if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, currentJob, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus expired: %v", err)
	}
	_, err = router2.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.FailedPrecondition || !strings.Contains(status.Convert(err).Message(), "still loading") {
		t.Fatalf("router2 NewSession after backoff expiry = %v, want retryable FailedPrecondition", err)
	}
	replaced, err := clientset.BatchV1().Jobs("ns").Get(ctx, jobName, metav1.GetOptions{})
	if err != nil || len(replaced.Status.Conditions) != 0 {
		t.Fatalf("expected router2 to replace expired failed job (err=%v, job=%+v)", err, replaced)
	}
}

func TestRegisterModel_BypassesAutoCompileFailureBackoff(t *testing.T) {
	ctx := t.Context()
	store := &fakeModelstore{compiled: false}
	s, clientset := newCatalogServer(t, store)
	s.compileFailureTTL = time.Hour // long backoff: RegisterModel must bypass it

	_, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("initial NewSession = %v, want FailedPrecondition", err)
	}
	jobName := compileJobName(weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, s.imageName))
	job, err := clientset.BatchV1().Jobs("ns").Get(ctx, jobName, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Get compile job: %v", err)
	}
	job.Status.Conditions = []batchv1.JobCondition{{
		Type:               batchv1.JobFailed,
		Status:             corev1.ConditionTrue,
		Reason:             "BackoffLimitExceeded",
		LastTransitionTime: metav1.NewTime(time.Now()),
	}}
	if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}

	if _, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"}); status.Code(err) != codes.Internal {
		t.Fatalf("expected compile failure during backoff, got %v", err)
	}

	// Watch for the replacement Job created by explicit RegisterModel and succeed it.
	go func() {
		for ctx.Err() == nil {
			j, gerr := clientset.BatchV1().Jobs("ns").Get(ctx, jobName, metav1.GetOptions{})
			if gerr == nil && len(j.Status.Conditions) == 0 && j.Status.Succeeded == 0 {
				store.mu.Lock()
				store.compiled = true
				store.mu.Unlock()
				j.Status.Succeeded = 1
				_, _ = clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, j, metav1.UpdateOptions{})
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
	}()

	resp, err := s.RegisterModel(ctx, &pb.RegisterModelRequest{Model: "org/M"})
	if err != nil {
		t.Fatalf("RegisterModel should bypass backoff and retry: %v", err)
	}
	if !resp.Compiled {
		t.Errorf("expected Compiled=true, got %+v", resp)
	}
}

func TestLoadByName_UnregisteredModelDoesNotAutoCompile(t *testing.T) {
	ctx := t.Context()
	s, clientset := newCatalogServer(t, &fakeModelstore{compiled: false})

	_, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/Unknown"})
	if status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("unregistered model code = %v (%v), want FailedPrecondition", status.Code(err), err)
	}
	msg := status.Convert(err).Message()
	if !strings.Contains(msg, "is not registered: call RegisterModel") {
		t.Errorf("unregistered model message = %q, want 'is not registered: call RegisterModel'", msg)
	}
	if strings.Contains(msg, "still loading") {
		t.Errorf("unregistered model must not return retryable still loading status: %q", msg)
	}
	jobs, err := clientset.BatchV1().Jobs("ns").List(ctx, metav1.ListOptions{})
	if err != nil || len(jobs.Items) != 0 {
		t.Fatalf("unregistered model should create 0 compile jobs, got %d (err=%v)", len(jobs.Items), err)
	}
}

func TestLoadByName_AutoCompileRequiresClusterAndImage(t *testing.T) {
	for _, tc := range []struct {
		name       string
		noCluster  bool
		emptyImage bool
		wantSubstr string
	}{
		{name: "local_agent_no_cluster", noCluster: true, wantSubstr: "requires a Kubernetes cluster"},
		{name: "no_executor_image", emptyImage: true, wantSubstr: "requires an executor image"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, _ := newCatalogServer(t, &fakeModelstore{compiled: false})
			if tc.noCluster {
				s.clientset = nil
			}
			if tc.emptyImage {
				s.imageName = ""
			}
			_, err := s.NewSession(t.Context(), &pb.NewSessionRequest{Model: "org/M"})
			if status.Code(err) != codes.FailedPrecondition {
				t.Fatalf("code = %v (%v), want FailedPrecondition", status.Code(err), err)
			}
			msg := status.Convert(err).Message()
			if !strings.Contains(msg, tc.wantSubstr) {
				t.Errorf("message = %q, want substring %q", msg, tc.wantSubstr)
			}
			if strings.Contains(msg, "still loading") {
				t.Errorf("permanent precondition failure must not match still loading: %q", msg)
			}
		})
	}
}

func TestChat_ForwardsAndRecordsFinishReason(t *testing.T) {
	ctx := t.Context()
	s, _ := newCatalogServer(t, &fakeModelstore{compiled: true})
	s.UseStats(1)
	executor := &loadingExecutor{chatFinishReason: "cache_limit"}
	s.UseExternalExecutors(ctx, []string{startExecutor(t, executor)})

	sess, err := s.NewSession(ctx, &pb.NewSessionRequest{Model: "org/M"})
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	reply, err := s.Chat(ctx, &pb.ChatRequest{SessionId: sess.GetSessionId(), Text: "hi", MaxNewTokens: 4096})
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if reply.GetFinishReason() != "cache_limit" {
		t.Fatalf("ChatResponse.FinishReason = %q, want %q", reply.GetFinishReason(), "cache_limit")
	}

	statsResp, err := s.GetModelStats(ctx, &pb.GetModelStatsRequest{Model: "org/M", Records: true})
	if err != nil {
		t.Fatalf("GetModelStats: %v", err)
	}
	if !strings.Contains(statsResp.GetRecordsJsonl(), `"finish_reason":"cache_limit"`) {
		t.Errorf("stats records missing finish_reason cache_limit: %s", statsResp.GetRecordsJsonl())
	}
}
